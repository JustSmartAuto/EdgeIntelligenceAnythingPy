using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Media.Imaging;

namespace Sam3SegmentationStudio
{
    internal static class XAnyLabelingExporter
    {
        public static void Export(string path, BitmapSource image, SegmentationResult result, string resultKind)
        {
            byte[] avif = ImageUtils.EncodeAvif(image, resultKind == "mask");
            var shapes = new List<Dictionary<string, object>>();
            var polygons = MaskPolygons.Extract(result.Mask, result.Width, result.Height);
            for (int i = 0; i < polygons.Count; i++)
            {
                shapes.Add(new Dictionary<string, object>
                {
                    ["label"] = polygons.Count == 1 ? "sam3" : "sam3_" + (i + 1),
                    ["score"] = result.Scores[result.BestIndex],
                    ["points"] = polygons[i],
                    ["group_id"] = null,
                    ["description"] = "",
                    ["difficult"] = false,
                    ["shape_type"] = "polygon",
                    ["flags"] = new Dictionary<string, object> { ["tool"] = "segment" },
                    ["attributes"] = new Dictionary<string, object> { ["tool"] = "segment", ["source"] = "Sam3SegmentationStudio" },
                    ["kie_linking"] = new object[0],
                    ["direction"] = 0
                });
            }
            var data = new Dictionary<string, object>
            {
                ["version"] = "3.2.1",
                ["flags"] = new Dictionary<string, object>
                {
                    ["classify"] = "",
                    ["dataset"] = "",
                    ["tool_version"] = "1.1",
                    ["result"] = resultKind,
                    ["image_format"] = "avif"
                },
                ["shapes"] = shapes,
                ["imagePath"] = "",
                ["imageData"] = Convert.ToBase64String(avif),
                ["imageHeight"] = result.Height,
                ["imageWidth"] = result.Width
            };
            var serializer = new JavaScriptSerializer { MaxJsonLength = int.MaxValue };
            File.WriteAllText(path, serializer.Serialize(data), new UTF8Encoding(false));
        }
    }
}
