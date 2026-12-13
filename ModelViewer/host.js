import * as browser from './browser.js';

export class Host extends browser.Host {

    constructor(options) {
        super();
        const settings = options || {};
        this._token = settings.token || '';
        this._customTitle = settings.title || '模型结构查看器';
    }

    // 跳过年龄检查、Consent、遥测与浏览器能力上报，完全离线运行。
    async view(view) {
        this._view = view;
    }

    // 所有网络请求自动追加访问令牌。
    async _fetch(url, headers, encoding, callback, timeout) {
        return super._fetch(this._withToken(url), headers, encoding, callback, timeout);
    }

    _withToken(url) {
        if (!this._token || typeof url !== 'string' || url.startsWith('data:') || url.includes('token=')) {
            return url;
        }
        return `${url}${url.includes('?') ? '&' : '?'}token=${encodeURIComponent(this._token)}`;
    }

    async execute(name, value) {
        switch (name) {
            case 'open':
                return super.execute(name, value);
            case 'close':
                window.parent.postMessage({ type: 'viewer-close' }, '*');
                return undefined;
            case 'about':
            case 'report-issue':
                return undefined;
            default:
                return super.execute(name, value);
        }
    }

    async message(message, alert, action) {
        const document = this.document;
        const text = document.getElementById('message-text');
        const button = document.getElementById('message-button');
        if (text) {
            text.innerText = message || '';
        }
        if (button) {
            if (action) {
                button.style.removeProperty('display');
                button.innerText = action;
            } else {
                button.style.display = 'none';
            }
            button.onclick = null;
        }
        if (alert) {
            document.body.setAttribute('class', 'alert');
        } else {
            document.body.classList.add('notification');
            document.body.classList.remove('default');
        }
    }
}

if (typeof window !== 'undefined' && window.exports) {
    window.exports.host = { Host };
}
