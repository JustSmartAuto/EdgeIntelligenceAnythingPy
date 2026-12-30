const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const read = rel => fs.readFileSync(path.join(root, rel), 'utf8');
const dataUri = (rel, mime) => `data:${mime};base64,${fs.readFileSync(path.join(root, rel)).toString('base64')}`;
const inlineJs = code => code.replace(/<\/script/gi, '<\\/script');

const manifest = JSON.parse(read('assets/manifest.json'));
const assets = {
  manifest,
  images: {
    'assets/template.png': dataUri('assets/template.png', 'image/png'),
    'assets/template_mask.png': dataUri('assets/template_mask.png', 'image/png')
  }
};
for (const row of manifest.images) {
  assets.images[row.file] = dataUri(row.file, 'image/jpeg');
}

const favicon = '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,' + encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="#0b2138"/><g fill="none" stroke="#5de2ff" stroke-width="3"><path d="M14 16 Q32 10 50 16 M12 32 Q32 28 52 32 M14 48 Q32 54 50 48 M16 14 Q10 32 16 50 M32 12 Q28 32 32 52 M48 14 Q54 32 48 50"/></g></svg>'
) + '">';

let appJs = read('demo/app.js');
appJs = appJs
  .replace("await (await fetch('assets/manifest.json')).json()", 'window.__SINGLEFILE__.manifest')
  .replace("loadImage('assets/template.png')", "loadImage(window.__SINGLEFILE__.images['assets/template.png'])")
  .replace("loadImage('assets/template_mask.png')", "loadImage(window.__SINGLEFILE__.images['assets/template_mask.png'])")
  .replace('loadImage(row.file)', "loadImage(window.__SINGLEFILE__.images[row.file])")
  .replace('loadImage(state.manifest.images[Number(sel.value)].file)', "loadImage(window.__SINGLEFILE__.images[state.manifest.images[Number(sel.value)].file])");

let html = read('index.html');
html = html.replace('<meta name="viewport" content="width=device-width, initial-scale=1">',
  '<meta name="viewport" content="width=device-width, initial-scale=1">\n' + favicon);
html = html.replace('<script src="vendor/tf.min.js"></script>', () => '<script>\n' + inlineJs(read('vendor/tf.min.js')) + '\n</script>');
html = html.replace('<script src="src/localmesh.js"></script>', () => '<script>\n' + inlineJs(read('src/localmesh.js')) + '\n</script>');
html = html.replace('<script src="demo/app.js"></script>',
  () => '<script>window.__SINGLEFILE__ = ' + JSON.stringify(assets) + ';</script>\n<script>\n' + inlineJs(appJs) + '\n</script>');

const out = path.join(root, 'index-single.html');
fs.writeFileSync(out, html);
console.log('Wrote', out, (fs.statSync(out).size / 1024 / 1024).toFixed(2), 'MB');
