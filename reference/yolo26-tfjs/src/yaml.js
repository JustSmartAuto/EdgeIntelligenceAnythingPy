// yaml.js —— 针对 ultralytics 模型配置子集的轻量 YAML 解析器
// 支持：# 注释、标量 key: value、缩进嵌套 map、inline 列表 [a, b, c]、行内列表项 `- [..]`
(function (global) {
  'use strict';
  const NS = global.YOLO26 || (global.YOLO26 = {});

  function stripComment(line) {
    // 移除行尾注释（本项目配置无字符串内含 # 的场景）
    const idx = line.indexOf('#');
    return idx >= 0 ? line.slice(0, idx) : line;
  }

  function parseScalar(tok) {
    tok = tok.trim();
    if (tok === '') return null;
    if (tok.startsWith('[') && tok.endsWith(']')) return parseInlineList(tok);
    if (tok === 'true' || tok === 'True') return true;
    if (tok === 'false' || tok === 'False') return false;
    if (tok === 'None' || tok === 'null') return null;
    if (/^-?\d+$/.test(tok)) return parseInt(tok, 10);
    if (/^-?\d*\.\d+(e[+-]?\d+)?$/i.test(tok) || /^-?\d+\.\d*$/.test(tok)) return parseFloat(tok);
    // 去掉可能的引号
    if ((tok.startsWith('"') && tok.endsWith('"')) || (tok.startsWith("'") && tok.endsWith("'"))) {
      return tok.slice(1, -1);
    }
    return tok;
  }

  function parseInlineList(s) {
    s = s.trim().slice(1, -1).trim();
    if (s === '') return [];
    const items = [];
    let depth = 0, cur = '';
    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (ch === '[') depth++;
      else if (ch === ']') depth--;
      if (ch === ',' && depth === 0) { items.push(parseScalar(cur)); cur = ''; }
      else cur += ch;
    }
    items.push(parseScalar(cur));
    return items;
  }

  function leadingSpaces(line) {
    let n = 0;
    while (n < line.length && line[n] === ' ') n++;
    return n;
  }

  function parseYaml(text) {
    const rawLines = text.split(/\r?\n/);
    const lines = [];
    for (const raw of rawLines) {
      const line = stripComment(raw);
      if (line.trim() === '') continue;
      lines.push({ indent: leadingSpaces(line), content: line.trim() });
    }
    const root = {};
    // 栈：{ indent, value }
    const stack = [{ indent: -1, value: root }];

    function peek() { return stack[stack.length - 1]; }

    for (let i = 0; i < lines.length; i++) {
      const { indent, content } = lines[i];
      while (stack.length > 1 && peek().indent >= indent) stack.pop();
      const parent = peek().value;

      if (content.startsWith('- ')) {
        const itemStr = content.slice(2).trim();
        if (!Array.isArray(parent)) {
          // 父应是数组（通常是上一级以空值声明的 key）
          throw new Error('YAML parse: list item under non-list at indent ' + indent);
        }
        parent.push(parseScalar(itemStr));
      } else {
        const colon = content.indexOf(':');
        if (colon < 0) throw new Error('YAML parse: missing colon: ' + content);
        const key = content.slice(0, colon).trim();
        const rest = content.slice(colon + 1).trim();
        if (rest === '') {
          // 下一行决定容器类型
          const next = lines[i + 1];
          const isList = next && next.indent > indent && next.content.startsWith('- ');
          const container = isList ? [] : {};
          if (Array.isArray(parent)) parent.push(container);
          else parent[key] = container;
          stack.push({ indent, value: container });
        } else {
          const val = parseScalar(rest);
          if (Array.isArray(parent)) parent.push(val);
          else parent[key] = val;
        }
      }
    }
    return root;
  }

  NS.yaml = { parseYaml, parseScalar };
})(typeof window !== 'undefined' ? window : globalThis);
