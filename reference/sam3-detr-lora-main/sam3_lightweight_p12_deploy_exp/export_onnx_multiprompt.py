"""导出固定7提示、单图、固定1008输入的纯神经网络ONNX，图像编码只算一次。"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from deploy import HERE, PACKAGE, PROMPTS, load_package
from sam3.model.data_misc import FindStage

from export_onnx import register_antialias_resize_symbolic


class FixedMultiPromptNetwork(nn.Module):
    """图像网络只跑一次，Grounding按提示批维度计算；输出首维为提示数。"""
    def __init__(self, model, prompts):
        super().__init__(); self.model=model; self.count=len(prompts)
        text=model.backbone.forward_text(prompts,device=model.device)
        self.register_buffer('language_features',text['language_features'])
        self.register_buffer('language_mask',text['language_mask'])
        self.register_buffer('language_embeds',text['language_embeds'])
        self.register_buffer('img_ids',torch.zeros(self.count,dtype=torch.long,device=model.device))
        self.register_buffer('text_ids',torch.arange(self.count,device=model.device))

    def forward(self,image):
        backbone=self.model.backbone.forward_image(image)
        backbone.update(language_features=self.language_features,
                        language_mask=self.language_mask,
                        language_embeds=self.language_embeds)
        find=FindStage(img_ids=self.img_ids,text_ids=self.text_ids,input_boxes=None,
            input_boxes_mask=None,input_boxes_label=None,input_points=None,input_points_mask=None)
        # 与单提示导出保持同样的空几何提示构造，不把图像相关几何编码常量化。
        prompt=self.model._get_dummy_prompt(self.count)
        output=self.model.forward_grounding(backbone,find,None,prompt)
        return (output['pred_logits'],output['presence_logit_dec'],
                output['pred_boxes'],output['pred_masks'])


@torch.inference_mode()
def main(a):
    if a.output.exists(): raise FileExistsError(f'避免覆盖已有ONNX：{a.output}')
    if not a.dynamo: register_antialias_resize_symbolic(a.tensorrt_compatible)
    model=load_package(a.package).float().to(a.device).eval()
    wrapper=FixedMultiPromptNetwork(model,a.prompt).eval()
    example=torch.zeros(1,3,1008,1008,device=a.device,dtype=torch.float32)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(wrapper,(example,),str(a.output),opset_version=18,
        input_names=['image'],output_names=['pred_logits','presence_logit_dec','pred_boxes','pred_masks'],
        dynamic_axes=None,dynamo=a.dynamo,do_constant_folding=False,external_data=True)
    import onnx
    graph=onnx.load(str(a.output),load_external_data=False)
    report={'format':'p12_fixed_multiprompt_onnx_v1','prompts':a.prompt,'prompt_count':len(a.prompt),
        'input':{'name':'image','shape':[1,3,1008,1008],'dtype':'float32_normalized'},
        'outputs':['pred_logits','presence_logit_dec','pred_boxes','pred_masks'],
        'output_first_dim':len(a.prompt),'opset':18,'nodes':len(graph.graph.node),
        'initializers':len(graph.graph.initializer),
        'tensorrt_compatible_resize':a.tensorrt_compatible,
        'onnx_mib':a.output.stat().st_size/2**20,
        'external_files':[p.name for p in a.output.parent.glob(a.output.name+'*') if p!=a.output]}
    a.output.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,default=PACKAGE)
    p.add_argument('--prompt',action='append',choices=PROMPTS,help='可重复；缺省用全部7个')
    p.add_argument('--output',type=Path,default=HERE/'weights/p12_all7_trt_fp32.onnx')
    p.add_argument('--dynamo',action='store_true',help='使用torch.export/Dynamo ONNX导出器')
    p.add_argument('--tensorrt-compatible',action='store_true',
                   help='导出时关闭TensorRT不支持的P8 Resize抗锯齿；必须另做精度校验')
    p.add_argument('--device',default='cuda:0'); a=p.parse_args()
    a.prompt=a.prompt or PROMPTS
    main(a)
