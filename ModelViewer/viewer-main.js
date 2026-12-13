const DEFAULT_TITLE = '模型结构查看器';

function post(message) {
    if (typeof window === 'undefined') {
        return;
    }
    const target = window.parent || window;
    target.postMessage(message, '*');
}

export function start() {
    const params = new URLSearchParams(window.location.search);
    const title = params.get('title') || DEFAULT_TITLE;
    const Host = window.exports.host.Host;
    const host = new Host({
        token: params.get('token') || '',
        title: title
    });

    window.addEventListener('error', (event) => {
        const message = (event && event.error && event.error.message) || (event && event.message) || String(event);
        post({ type: 'viewer-error', message: message });
    });

    const view = new window.exports.view.View(host);
    window.__view__ = view;

    const open = view.open.bind(view);
    view.open = async (context) => {
        try {
            const model = await open(context);
            const module = model && Array.isArray(model.modules) && model.modules.length > 0 ? model.modules[0] : null;
            post({
                type: 'viewer-opened',
                format: model && model.format ? model.format : '',
                nodeCount: module && Array.isArray(module.nodes) ? module.nodes.length : 0
            });
            return model;
        } catch (error) {
            post({ type: 'viewer-error', message: error && error.message ? error.message : String(error) });
            throw error;
        }
    };

    return view.start().then(async () => {
        document.title = title;
        const theme = params.get('theme');
        if (theme === 'dark' || theme === 'light') {
            // View.show() 会重置 body 的 class 列表，这里持续保持主题类。
            const apply = () => {
                if (!document.body.classList.contains(theme)) {
                    document.body.classList.add(theme);
                }
            };
            apply();
            const observer = new MutationObserver(apply);
            observer.observe(document.body, { attributes: true, attributeFilter: ['class'] });
        }
        try {
            const i18n = await import('./i18n.js');
            i18n.translate(document);
        } catch {
            // 汉化失败不影响查看器运行
        }
        post({ type: 'viewer-ready', source: params.get('source') || '' });
    });
}

if (typeof window !== 'undefined' && window.exports) {
    window.exports['viewer-main'] = { start };
}
