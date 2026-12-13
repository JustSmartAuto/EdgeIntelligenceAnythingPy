// 查看器中文界面翻译层：只替换已知英文文案，未知文本保持原样。
const TEXT = new Map([
    ['Model Properties', '模型属性'],
    ['Target Properties', '当前图属性'],
    ['Zoom In', '放大'],
    ['Zoom Out', '缩小'],
    ['Actual Size', '实际大小'],
    ['Find...', '查找…'],
    ['Find', '查找'],
    ['Show Attributes', '显示属性'],
    ['Hide Attributes', '隐藏属性'],
    ['Show Weights', '显示权重'],
    ['Hide Weights', '隐藏权重'],
    ['Show Names', '显示名称'],
    ['Hide Names', '隐藏名称'],
    ['Show Horizontal', '横向布局'],
    ['Show Vertical', '纵向布局'],
    ['Export as PNG', '导出 PNG'],
    ['Export as SVG', '导出 SVG'],
    ['Attributes', '属性'],
    ['Inputs', '输入'],
    ['Outputs', '输出'],
    ['Metadata', '元数据'],
    ['Metrics', '指标'],
    ['Type', '类型'],
    ['Shape', '形状'],
    ['Format', '格式'],
    ['Producer', '生产者'],
    ['Version', '版本'],
    ['Description', '描述'],
    ['File', '文件'],
    ['Edit', '编辑'],
    ['View', '视图'],
    ['Help', '帮助'],
    ['Open...', '打开…'],
    ['Back', '返回'],
    ['Graph Properties', '图属性'],
    ['Function Properties', '函数属性'],
    ['Weights Properties', '权重属性'],
    // 侧边栏属性名以小写形式呈现
    ['format', '格式'],
    ['producer', '生产者'],
    ['version', '版本'],
    ['description', '描述'],
    ['type', '类型'],
    ['shape', '形状']
]);

const LABELS = new Set(['menu-label', 'menu-group-header', 'sidebar-section', 'sidebar-title']);

let observer = null;
let translating = false;

function lookup(value) {
    if (typeof value !== 'string') {
        return null;
    }
    const text = value.trim();
    if (text.length === 0) {
        return null;
    }
    const key = text.split('&').join('');
    if (!TEXT.has(key)) {
        return null;
    }
    return TEXT.get(key);
}

function translateAttribute(element, name) {
    if (!element.hasAttribute || !element.hasAttribute(name)) {
        return;
    }
    const value = element.getAttribute(name);
    const result = lookup(value);
    if (result !== null && result !== value) {
        element.setAttribute(name, result);
    }
}

function translateElement(element) {
    if (!element || element.nodeType !== 1) {
        return;
    }
    translateAttribute(element, 'title');
    translateAttribute(element, 'placeholder');
    if (element.tagName === 'INPUT') {
        translateAttribute(element, 'value');
    }
    const label = typeof element.getAttribute === 'function' ? element.getAttribute('class') : null;
    const leaf = element.childElementCount === 0;
    if (!leaf && !(label && label.split(' ').some((name) => LABELS.has(name)))) {
        return;
    }
    const result = lookup(element.textContent);
    if (result !== null && result !== element.textContent) {
        element.textContent = result;
    }
}

function apply(root) {
    if (!root) {
        return;
    }
    translating = true;
    try {
        translateElement(root);
        if (root.querySelectorAll) {
            for (const element of Array.from(root.querySelectorAll('*'))) {
                translateElement(element);
            }
        }
    } finally {
        translating = false;
    }
}

function observe() {
    if (observer || typeof MutationObserver !== 'function') {
        return;
    }
    const targets = [document.getElementById('sidebar'), document.getElementById('menu')].filter((element) => element);
    if (targets.length === 0) {
        return;
    }
    observer = new MutationObserver(() => {
        if (translating) {
            return;
        }
        apply(document.getElementById('sidebar'));
        apply(document.getElementById('menu'));
    });
    const options = { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ['title', 'placeholder', 'value'] };
    for (const target of targets) {
        observer.observe(target, options);
    }
}

export function translate(root) {
    apply(root || document);
    observe();
}
