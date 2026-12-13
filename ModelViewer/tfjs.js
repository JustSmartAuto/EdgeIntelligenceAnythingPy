// TensorFlow.js LayersModel / GraphModel 解析器（Netron 9.4.0 未内置该格式）。
const tfjs = {};

const MAX_DEPTH = 8;

const SKIP_ATTRIBUTES = new Set([
    'name', 'trainable', 'dtype',
    'kernel_initializer', 'bias_initializer',
    'kernel_regularizer', 'bias_regularizer', 'activity_regularizer',
    'kernel_constraint', 'bias_constraint'
]);

const DATA_TYPES = new Map([
    ['bool', 'boolean'],
    ['boolean', 'boolean']
]);

const DATA_SIZES = new Map([
    ['boolean', 1], ['bool', 1],
    ['int8', 1], ['uint8', 1],
    ['int16', 2], ['uint16', 2], ['float16', 2], ['bfloat16', 2],
    ['int32', 4], ['uint32', 4], ['float32', 4],
    ['int64', 8], ['uint64', 8], ['float64', 8], ['complex64', 8], ['complex128', 16]
]);

const GRAPH_DATA_TYPES = new Map([
    [1, 'float32'], [2, 'float64'], [3, 'int32'], [4, 'uint8'], [5, 'int16'], [6, 'int8'],
    [8, 'complex64'], [9, 'int64'], [10, 'boolean'], [14, 'bfloat16'], [17, 'uint16'],
    [18, 'complex128'], [19, 'float16'], [22, 'uint32'], [23, 'uint64']
]);

function dataType(dtype) {
    if (typeof dtype !== 'string' || dtype.length === 0) {
        return 'float32';
    }
    return DATA_TYPES.get(dtype) || dtype;
}

function dataSize(dtype) {
    const size = DATA_SIZES.get(dtype);
    return size === undefined ? 4 : size;
}

function elements(shape) {
    if (!Array.isArray(shape) || shape.length === 0) {
        return 1;
    }
    return shape.reduce((total, size) => total * (typeof size === 'number' && size > 0 ? size : 1), 1);
}

function formatValue(value) {
    if (value === null || value === undefined) {
        return 'null';
    }
    if (Array.isArray(value)) {
        return value.join(', ');
    }
    if (typeof value === 'object') {
        if (typeof value.class_name === 'string') {
            return value.class_name;
        }
        return JSON.stringify(value);
    }
    return String(value);
}

function attributes(config, skip) {
    const result = [];
    if (!config || typeof config !== 'object') {
        return result;
    }
    for (const [name, value] of Object.entries(config)) {
        if (SKIP_ATTRIBUTES.has(name) || (skip && skip.has(name))) {
            continue;
        }
        result.push({ name: name, value: formatValue(value) });
    }
    return result;
}

tfjs.Error = class extends Error {
    constructor(message) {
        super(message);
        this.name = 'TFJS 模型加载失败';
    }
};

tfjs.TensorType = class {
    constructor(type, shape) {
        this.dataType = type;
        this.shape = new tfjs.TensorShape(shape);
    }
};

tfjs.TensorShape = class {
    constructor(dimensions) {
        this.dimensions = dimensions;
    }

    toString() {
        return this.dimensions.length > 0 ? `[${this.dimensions.join(',')}]` : '';
    }
};

tfjs.Argument = class {
    constructor(name, value) {
        this.name = name;
        this.value = Array.isArray(value) ? value : [value];
    }
};

tfjs.Value = class {
    constructor(name, type, initializer) {
        this.name = name;
        this.type = type || null;
        this.initializer = initializer || null;
    }
};

tfjs.Tensor = class {
    constructor(spec, reader, paths, offset, length) {
        this.name = spec.name;
        this.type = new tfjs.TensorType(dataType(spec.dtype), Array.isArray(spec.shape) ? spec.shape : []);
        this.encoding = '<';
        this.paths = paths;
        this.offset = offset;
        this.length = length;
        this.metrics = [];
        this._reader = reader;
        this._data = null;
    }

    peek() {
        return this._data;
    }

    get data() {
        return this._data;
    }

    get values() {
        return this._data;
    }

    async read() {
        if (!this._data) {
            this._data = await this._reader.read(this);
        }
        return this._data;
    }
};

tfjs.ConstTensor = class {
    constructor(name, content, shape, dtype) {
        this.name = name;
        this.type = new tfjs.TensorType(dataType(dtype), shape);
        this.encoding = '<';
        this.metrics = [];
        this._content = content;
        this._data = null;
    }

    peek() {
        return this._data;
    }

    get data() {
        return this._data;
    }

    get values() {
        return this._data;
    }

    async read() {
        if (!this._data) {
            const binary = window.atob(this._content);
            const data = new Uint8Array(binary.length);
            for (let i = 0; i < binary.length; i++) {
                data[i] = binary.charCodeAt(i);
            }
            this._data = data;
        }
        return this._data;
    }
};

tfjs.WeightReader = class {
    constructor(context, manifest) {
        this._context = context;
        this._files = new Map();
        this._groups = new Map();
        this.tensors = [];
        for (const group of Array.isArray(manifest) ? manifest : []) {
            if (!group || typeof group !== 'object') {
                continue;
            }
            const paths = Array.isArray(group.paths) ? group.paths.filter((path) => typeof path === 'string') : [];
            const specs = Array.isArray(group.weights) ? group.weights : [];
            let offset = 0;
            for (const spec of specs) {
                if (!spec || typeof spec.name !== 'string') {
                    continue;
                }
                const shape = Array.isArray(spec.shape) ? spec.shape : [];
                const length = elements(shape) * dataSize(spec.dtype);
                this.tensors.push(new tfjs.Tensor(spec, this, paths, offset, length));
                offset += length;
            }
        }
    }

    async read(tensor) {
        const bytes = await this._group(tensor.paths);
        const end = tensor.offset + tensor.length;
        if (end > bytes.length) {
            throw new tfjs.Error(`权重数据不足，无法读取 '${tensor.name}'。`);
        }
        return bytes.subarray(tensor.offset, end);
    }

    async _group(paths) {
        if (paths.length === 0) {
            throw new tfjs.Error('权重清单缺少文件路径。');
        }
        const key = paths.join('|');
        if (!this._groups.has(key)) {
            this._groups.set(key, this._load(paths));
        }
        return this._groups.get(key);
    }

    async _load(paths) {
        const chunks = [];
        for (const path of paths) {
            chunks.push(await this._file(path));
        }
        if (chunks.length === 1) {
            return chunks[0];
        }
        let size = 0;
        for (const chunk of chunks) {
            size += chunk.length;
        }
        const buffer = new Uint8Array(size);
        let offset = 0;
        for (const chunk of chunks) {
            buffer.set(chunk, offset);
            offset += chunk.length;
        }
        return buffer;
    }

    async _file(path) {
        if (!this._files.has(path)) {
            const request = (async () => {
                const context = await this._context.fetch(path);
                const stream = context && context.stream ? context.stream : null;
                if (!stream) {
                    throw new tfjs.Error(`无法读取权重文件 '${path}'。`);
                }
                const data = stream.read();
                return data instanceof Uint8Array ? data : new Uint8Array(data);
            })();
            request.catch(() => this._files.delete(path));
            this._files.set(path, request);
        }
        return this._files.get(path);
    }
};

tfjs.Node = class {
    constructor(layer, index, name) {
        const config = layer && layer.config && typeof layer.config === 'object' ? layer.config : {};
        const className = layer && typeof layer.class_name === 'string' && layer.class_name.length > 0 ? layer.class_name : 'Layer';
        const fallback = typeof config.name === 'string' && config.name.length > 0 ? config.name : `${className}_${index}`;
        this.name = name || fallback;
        this.layerName = this.name;
        this.type = { name: className };
        this.inputs = [];
        this.outputs = [];
        this.attributes = attributes(config);
        this.metadata = [];
        this.metrics = [];
    }
};

function layerNameOf(layer, index) {
    const config = layer && layer.config && typeof layer.config === 'object' ? layer.config : {};
    if (typeof config.name === 'string' && config.name.length > 0) {
        return config.name;
    }
    if (typeof layer.name === 'string' && layer.name.length > 0) {
        return layer.name;
    }
    const className = typeof layer.class_name === 'string' && layer.class_name.length > 0 ? layer.class_name : 'Layer';
    return `${className}_${index}`;
}

function inputSignature(layers) {
    for (const layer of layers) {
        const config = layer && layer.config && typeof layer.config === 'object' ? layer.config : null;
        if (config && Array.isArray(config.batch_input_shape)) {
            return {
                shape: config.batch_input_shape.map((size) => (size === null || size === undefined ? '?' : size)),
                dtype: typeof config.dtype === 'string' ? config.dtype : 'float32'
            };
        }
    }
    return null;
}

function createLayerNode(layer, index, depth) {
    const config = layer && layer.config && typeof layer.config === 'object' ? layer.config : {};
    const className = typeof layer.class_name === 'string' ? layer.class_name : 'Layer';
    const node = new tfjs.Node(layer, index);
    if ((className === 'Sequential' || className === 'Functional' || className === 'Model') && Array.isArray(config.layers) && depth < MAX_DEPTH) {
        node.type = buildLayers(layer, depth + 1);
        node.attributes = attributes(config, new Set(['layers', 'input_layers', 'output_layers']));
    } else if (config.layer && typeof config.layer === 'object' && typeof config.layer.class_name === 'string') {
        const inner = config.layer;
        node.type = { name: inner.class_name };
        if (inner.config && typeof inner.config === 'object') {
            node.attributes = attributes(inner.config);
        }
    }
    return node;
}

function normalizeInbound(layer) {
    const raw = Array.isArray(layer.inbound_nodes) ? layer.inbound_nodes : [];
    const entries = [];
    for (const item of raw) {
        if (!Array.isArray(item) || item.length === 0) {
            continue;
        }
        if (Array.isArray(item[0])) {
            const connections = item.filter((connection) => Array.isArray(connection) && typeof connection[0] === 'string');
            if (connections.length > 0) {
                entries.push(connections);
            }
        } else if (typeof item[0] === 'string') {
            entries.push([item]);
        }
    }
    return entries;
}

function buildSequential(topology, layers, depth) {
    const config = topology.config && typeof topology.config === 'object' ? topology.config : {};
    const module = {
        name: typeof config.name === 'string' && config.name.length > 0 ? config.name : 'model',
        inputs: [],
        outputs: [],
        nodes: [],
        metadata: [],
        metrics: []
    };
    const signature = inputSignature(layers);
    const input = new tfjs.Value('input', signature ? new tfjs.TensorType(dataType(signature.dtype), signature.shape) : null, null);
    module.inputs.push(new tfjs.Argument('input', [input]));
    let previous = input;
    for (let index = 0; index < layers.length; index++) {
        const layer = layers[index];
        if (!layer || typeof layer !== 'object') {
            continue;
        }
        if (layer.class_name === 'InputLayer') {
            continue;
        }
        const node = createLayerNode(layer, index, depth);
        node.inputs.push(new tfjs.Argument('input', [previous]));
        const output = new tfjs.Value(`${node.name}:0`, null, null);
        node.outputs.push(new tfjs.Argument('output', [output]));
        previous = output;
        module.nodes.push(node);
    }
    if (module.nodes.length > 0) {
        const last = module.nodes[module.nodes.length - 1];
        module.outputs.push(new tfjs.Argument('output', [last.outputs[0].value[0]]));
    }
    return module;
}

function buildFunctional(topology, layers, depth) {
    const config = topology.config && typeof topology.config === 'object' ? topology.config : {};
    const module = {
        name: typeof config.name === 'string' && config.name.length > 0 ? config.name : 'model',
        inputs: [],
        outputs: [],
        nodes: [],
        metadata: [],
        metrics: []
    };
    const layerMap = new Map();
    const inbound = new Map();
    const inputLayers = new Set();
    const nodes = new Map();
    const values = new Map();
    const value = (key) => {
        if (!values.has(key)) {
            values.set(key, new tfjs.Value(key, null, null));
        }
        return values.get(key);
    };
    for (let index = 0; index < layers.length; index++) {
        const layer = layers[index];
        if (!layer || typeof layer !== 'object') {
            continue;
        }
        const name = layerNameOf(layer, index);
        layerMap.set(name, layer);
        const entries = normalizeInbound(layer);
        inbound.set(name, entries);
        if (layer.class_name === 'InputLayer') {
            inputLayers.add(name);
        }
        const count = Math.max(1, entries.length);
        for (let i = 0; i < count; i++) {
            const node = new tfjs.Node(layer, i, name);
            if (count > 1) {
                node.name = `${name}#${i}`;
                node.layerName = name;
            }
            nodes.set(`${name}:${i}`, node);
        }
    }
    const tensorIndex = new Map();
    for (const entries of inbound.values()) {
        for (const connections of entries) {
            for (const connection of connections) {
                const sourceName = connection[0];
                if (typeof sourceName !== 'string') {
                    continue;
                }
                const sourceIndex = Number(connection[1]) || 0;
                const index = Number(connection[2]) || 0;
                const key = `${sourceName}:${sourceIndex}`;
                tensorIndex.set(key, Math.max(tensorIndex.has(key) ? tensorIndex.get(key) : 0, index));
            }
        }
    }
    const signature = inputSignature(layers);
    const input = new tfjs.Value('input', signature ? new tfjs.TensorType(dataType(signature.dtype), signature.shape) : null, null);
    module.inputs.push(new tfjs.Argument('input', [input]));
    const resolve = (name, index, tensor) => {
        const layer = layerMap.get(name);
        if (inputLayers.has(name) || (layer && layer.class_name === 'InputLayer')) {
            return input;
        }
        return value(`${name}:${index}:${tensor}`);
    };
    for (const [name, entries] of inbound) {
        const count = Math.max(1, entries.length);
        for (let i = 0; i < count; i++) {
            const node = nodes.get(`${name}:${i}`);
            const connections = entries[i];
            if (Array.isArray(connections) && connections.length > 0) {
                for (const connection of connections) {
                    const sourceName = connection[0];
                    const sourceIndex = Number(connection[1]) || 0;
                    const index = Number(connection[2]) || 0;
                    node.inputs.push(new tfjs.Argument(`${sourceName}:${index}`, [resolve(sourceName, sourceIndex, index)]));
                }
            } else {
                node.inputs.push(new tfjs.Argument('input', [input]));
            }
            const key = `${name}:${i}`;
            const max = tensorIndex.has(key) ? tensorIndex.get(key) : 0;
            const list = [];
            for (let t = 0; t <= max; t++) {
                list.push(value(`${name}:${i}:${t}`));
            }
            node.outputs.push(new tfjs.Argument('output', list));
        }
    }
    for (const [name, entries] of inbound) {
        if (inputLayers.has(name)) {
            continue;
        }
        const count = Math.max(1, entries.length);
        for (let i = 0; i < count; i++) {
            module.nodes.push(nodes.get(`${name}:${i}`));
        }
    }
    const consumed = new Set();
    for (const entries of inbound.values()) {
        for (const connections of entries) {
            for (const connection of connections) {
                if (inputLayers.has(connection[0])) {
                    continue;
                }
                consumed.add(`${connection[0]}:${Number(connection[1]) || 0}`);
            }
        }
    }
    const outputLayers = Array.isArray(config.output_layers) ? config.output_layers : null;
    if (outputLayers && outputLayers.length > 0) {
        const list = typeof outputLayers[0] === 'string' ? [outputLayers] : outputLayers;
        for (const entry of list) {
            if (!Array.isArray(entry) || typeof entry[0] !== 'string') {
                continue;
            }
            const name = entry[0];
            const index = Number(entry[1]) || 0;
            const tensor = Number(entry[2]) || 0;
            module.outputs.push(new tfjs.Argument(`${name}:${tensor}`, [resolve(name, index, tensor)]));
        }
    }
    if (module.outputs.length === 0) {
        for (const [key, node] of nodes) {
            if (consumed.has(key) || inputLayers.has(node.layerName)) {
                continue;
            }
            module.outputs.push(new tfjs.Argument(node.name, [node.outputs[0].value[0]]));
        }
    }
    return module;
}

function buildLayers(topology, depth) {
    if (!topology || typeof topology !== 'object') {
        throw new tfjs.Error('缺少 modelTopology，无法还原模型结构。');
    }
    const config = topology.config && typeof topology.config === 'object' ? topology.config : null;
    let layers = config && Array.isArray(config.layers) ? config.layers : (Array.isArray(topology.layers) ? topology.layers : null);
    if (!layers) {
        if (typeof topology.class_name === 'string') {
            layers = [topology];
        } else {
            throw new tfjs.Error('缺少 modelTopology.config.layers，无法还原模型结构。');
        }
    }
    const functional = layers.some((layer) => Array.isArray(layer && layer.inbound_nodes) && layer.inbound_nodes.length > 0);
    return functional ? buildFunctional(topology, layers, depth) : buildSequential(topology, layers, depth);
}

function tfDataType(value) {
    return GRAPH_DATA_TYPES.get(value) || 'float32';
}

function attributeValue(attribute) {
    if (attribute === null || attribute === undefined) {
        return 'null';
    }
    if (typeof attribute !== 'object') {
        return String(attribute);
    }
    if (attribute.s !== undefined) {
        return String(attribute.s);
    }
    if (attribute.i !== undefined) {
        return String(attribute.i);
    }
    if (attribute.f !== undefined) {
        return String(attribute.f);
    }
    if (attribute.b !== undefined) {
        return attribute.b ? 'true' : 'false';
    }
    if (attribute.type !== undefined) {
        return tfDataType(attribute.type);
    }
    if (attribute.shape && Array.isArray(attribute.shape.dim)) {
        return `[${attribute.shape.dim.map((dim) => (dim && dim.size !== undefined ? dim.size : 0)).join(', ')}]`;
    }
    if (attribute.tensor && typeof attribute.tensor === 'object') {
        const shape = Array.isArray(attribute.tensor.tensor_shape && attribute.tensor.tensor_shape.dim)
            ? attribute.tensor.tensor_shape.dim.map((dim) => (dim && dim.size !== undefined ? dim.size : 0))
            : [];
        return `${tfDataType(attribute.tensor.dtype)} [${shape.join(', ')}]`;
    }
    if (attribute.list && typeof attribute.list === 'object') {
        const key = ['s', 'i', 'f', 'b', 'type', 'shape'].find((name) => Array.isArray(attribute.list[name]));
        if (key) {
            return attribute.list[key].map((item) => attributeValue({ [key]: item })).join(', ');
        }
        return JSON.stringify(attribute.list);
    }
    return JSON.stringify(attribute);
}

function graphAttributes(attr) {
    const result = [];
    if (!attr || typeof attr !== 'object') {
        return result;
    }
    for (const [name, value] of Object.entries(attr)) {
        result.push({ name: name, value: attributeValue(value) });
    }
    return result;
}

function constTensor(node) {
    const value = node && node.attr && node.attr.value ? node.attr.value : null;
    if (!value || !value.tensor || typeof value.tensor !== 'object') {
        return null;
    }
    const tensor = value.tensor;
    if (typeof tensor.tensor_content !== 'string' || tensor.tensor_content.length === 0) {
        return null;
    }
    const shape = Array.isArray(tensor.tensor_shape && tensor.tensor_shape.dim)
        ? tensor.tensor_shape.dim.map((dim) => Number(dim && dim.size !== undefined ? dim.size : 0) || 0)
        : [];
    return new tfjs.ConstTensor(node.name, tensor.tensor_content, shape, tfDataType(tensor.dtype));
}

function buildGraph(topology) {
    const nodes = Array.isArray(topology.node) ? topology.node : [];
    if (nodes.length === 0) {
        throw new tfjs.Error('缺少 modelTopology.node，无法还原计算图。');
    }
    const module = { name: 'graph', inputs: [], outputs: [], nodes: [], metadata: [], metrics: [] };
    const values = new Map();
    const value = (key) => {
        if (!values.has(key)) {
            values.set(key, new tfjs.Value(key, null, null));
        }
        return values.get(key);
    };
    const outputs = new Map();
    for (const node of nodes) {
        if (!node || typeof node.name !== 'string') {
            continue;
        }
        for (const input of Array.isArray(node.input) ? node.input : []) {
            const text = String(input);
            if (text.length === 0) {
                continue;
            }
            const key = text.startsWith('^') ? text.substring(1) : text;
            const name = key.includes(':') ? key : `${key}:0`;
            const base = name.substring(0, name.lastIndexOf(':'));
            const index = Number(name.substring(name.lastIndexOf(':') + 1)) || 0;
            outputs.set(base, Math.max(outputs.has(base) ? outputs.get(base) : 0, index));
        }
    }
    for (const node of nodes) {
        if (!node || typeof node.name !== 'string') {
            continue;
        }
        const object = {
            name: node.name,
            layerName: node.name,
            type: { name: typeof node.op === 'string' && node.op.length > 0 ? node.op : 'Op' },
            inputs: [],
            outputs: [],
            attributes: graphAttributes(node.attr),
            metadata: [],
            metrics: []
        };
        for (const input of Array.isArray(node.input) ? node.input : []) {
            const text = String(input);
            if (text.length === 0 || text.startsWith('^')) {
                continue;
            }
            const key = text.includes(':') ? text : `${text}:0`;
            object.inputs.push(new tfjs.Argument(key, [value(key)]));
        }
        const tensor = node.op === 'Const' ? constTensor(node) : null;
        if (tensor) {
            object.inputs.push(new tfjs.Argument(tensor.name, [new tfjs.Value(tensor.name, tensor.type, tensor)]));
        }
        const max = outputs.has(node.name) ? outputs.get(node.name) : 0;
        const list = [];
        for (let index = 0; index <= max; index++) {
            list.push(value(`${node.name}:${index}`));
        }
        object.outputs.push(new tfjs.Argument('output', list));
        module.nodes.push(object);
    }
    const consumed = new Set();
    for (const node of module.nodes) {
        for (const argument of node.inputs) {
            for (const item of argument.value) {
                if (item && !item.initializer) {
                    consumed.add(item.name);
                }
            }
        }
    }
    for (const node of module.nodes) {
        const first = node.outputs[0].value[0];
        if (!consumed.has(first.name)) {
            module.outputs.push(new tfjs.Argument(node.name, [first]));
        }
    }
    return module;
}

function producerOf(object) {
    if (typeof object.generatedBy === 'string' && object.generatedBy.length > 0) {
        return object.generatedBy;
    }
    if (typeof object.convertedBy === 'string' && object.convertedBy.length > 0) {
        return object.convertedBy;
    }
    if (object.versions && typeof object.versions.producer === 'string' && object.versions.producer.length > 0) {
        return `tfjs ${object.versions.producer}`;
    }
    return 'TensorFlow.js';
}

function modelNameOf(topology) {
    if (topology && topology.config && typeof topology.config.name === 'string' && topology.config.name.length > 0) {
        return topology.config.name;
    }
    if (topology && typeof topology.name === 'string' && topology.name.length > 0) {
        return topology.name;
    }
    return '';
}

function bindWeights(module, reader, model) {
    const byName = new Map();
    for (const node of module.nodes) {
        byName.set(node.layerName || node.name, node);
        if (node.name !== node.layerName) {
            byName.set(node.name, node);
        }
    }
    const parameters = new Map();
    let total = 0;
    const unmatched = [];
    for (const tensor of reader.tensors) {
        const prefix = tensor.name.split('/')[0];
        const node = byName.get(prefix);
        const shape = tensor.type.shape.dimensions;
        const count = elements(shape);
        if (node) {
            node.inputs.push(new tfjs.Argument(tensor.name, [new tfjs.Value(tensor.name, tensor.type, tensor)]));
            node.metadata.push({ name: tensor.name, value: `${tensor.type.dataType} [${shape.join(', ')}]` });
            parameters.set(node, (parameters.get(node) || 0) + count);
            total += count;
        } else {
            unmatched.push(tensor);
        }
    }
    for (const [node, count] of parameters) {
        node.metrics.push({ name: 'parameters', value: count });
    }
    for (const tensor of unmatched.slice(0, 50)) {
        const shape = tensor.type.shape.dimensions;
        model.metadata.push({ name: tensor.name, value: `${tensor.type.dataType} [${shape.join(', ')}]` });
    }
    if (unmatched.length > 50) {
        model.metadata.push({ name: 'unmatched weights', value: `共 ${unmatched.length} 个权重未匹配到层` });
    }
    return total;
}

tfjs.Model = class {
    constructor(object, context, kind) {
        const topology = object && object.modelTopology && typeof object.modelTopology === 'object' ? object.modelTopology : object;
        if (!topology || typeof topology !== 'object') {
            throw new tfjs.Error('缺少 modelTopology，无法还原模型结构。');
        }
        this.format = kind === 'graph' ? 'TensorFlow.js GraphModel' : 'TensorFlow.js LayersModel';
        this.producer = producerOf(object);
        this.name = modelNameOf(topology);
        this.metadata = [];
        this.metrics = [];
        this.modules = [];
        this._reader = new tfjs.WeightReader(context, Array.isArray(object.weightsManifest) ? object.weightsManifest : []);
        const module = kind === 'graph' ? buildGraph(topology) : buildLayers(topology, 0);
        module.name = typeof module.name === 'string' && module.name.length > 0 ? module.name : 'model';
        this.modules.push(module);
        const parameters = bindWeights(module, this._reader, this);
        if (parameters > 0) {
            this.metrics.push({ name: 'parameters', value: parameters, type: 'attribute' });
        }
    }
};

function trainMetrics(config) {
    const source = Object.assign({}, config, config.metrics && typeof config.metrics === 'object' ? config.metrics : {});
    const metrics = [];
    for (const name of ['valAccuracy', 'valMAP50', 'valDice']) {
        if (typeof source[name] === 'number') {
            metrics.push({ name: name, value: source[name], type: 'percentage' });
        }
    }
    for (const name of ['epochs', 'bestEpoch', 'parameters']) {
        if (typeof source[name] === 'number') {
            metrics.push({ name: name, value: source[name], type: 'attribute' });
        }
    }
    return metrics;
}

tfjs.loadTrainConfig = async function(model, context) {
    let config = null;
    try {
        const configContext = await context.fetch('train_config.json');
        config = await configContext.peek('json');
    } catch {
        return;
    }
    if (!config || typeof config !== 'object') {
        return;
    }
    for (const name of ['task', 'arch', 'inputSize', 'classes', 'backend', 'tfjsVersion', 'dataset']) {
        const value = config[name];
        if (value === undefined || value === null) {
            continue;
        }
        model.metadata.push({ name: name, value: formatValue(value) });
    }
    for (const metric of trainMetrics(config)) {
        if (model.metrics.some((entry) => entry.name === metric.name)) {
            continue;
        }
        model.metrics.push(metric);
    }
};

tfjs.ModelFactory = class {
    async match(context) {
        const obj = await context.peek('json');
        if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
            return null;
        }
        const topology = obj.modelTopology && typeof obj.modelTopology === 'object' ? obj.modelTopology : null;
        if (topology && Array.isArray(topology.node)) {
            return context.set('tfjs.graph', obj);
        }
        if (obj.model_config && typeof obj.model_config === 'object') {
            return context.set('tfjs.graph', obj);
        }
        if (obj.format === 'graph-model') {
            return context.set('tfjs.graph', obj);
        }
        if (obj.format === 'layers-model' && topology) {
            return context.set('tfjs.layers', obj);
        }
        if (topology) {
            return context.set('tfjs.layers', obj);
        }
        if (typeof obj.class_name === 'string' && obj.config && typeof obj.config === 'object') {
            return context.set('tfjs.topology', obj);
        }
        return null;
    }

    async open(context) {
        let model = null;
        switch (context.type) {
            case 'tfjs.layers':
                model = new tfjs.Model(context.value, context, 'layers');
                break;
            case 'tfjs.topology':
                model = new tfjs.Model({ modelTopology: context.value }, context, 'layers');
                break;
            case 'tfjs.graph':
                model = new tfjs.Model(context.value, context, 'graph');
                break;
            default:
                throw new tfjs.Error(`不支持的 TFJS 模型类型：${context.type}`);
        }
        await tfjs.loadTrainConfig(model, context);
        return model;
    }
};

export const ModelFactory = tfjs.ModelFactory;
