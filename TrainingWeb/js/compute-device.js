(function (root) {
  'use strict';

  var devices = [];
  var deviceById = {};
  var backendSelect = null;
  var deviceSelect = null;
  var statusEl = null;
  var logFn = function () {};
  var scanPromise = null;
  var active = null;

  function errorText(error) {
    return String((error && (error.message || error.reason)) || error || '未知错误');
  }

  function backendName(name) {
    return name === 'webgpu' ? 'WebGPU' : name === 'webgl' ? 'WebGL' : 'CPU';
  }

  function setStatus(text) {
    if (statusEl) statusEl.textContent = text;
  }

  function log(text) {
    if (logFn) logFn(text);
  }

  async function getAdapterInfo(adapter) {
    if (!adapter) return {};
    if (adapter.info) return adapter.info;
    if (typeof adapter.requestAdapterInfo === 'function') {
      try { return await adapter.requestAdapterInfo(); } catch (e) { return {}; }
    }
    return {};
  }

  function adapterKey(info, preference) {
    var parts = [info.vendor, info.architecture, info.device, info.description]
      .map(function (v) { return String(v || '').trim().toLowerCase(); });
    return parts.some(function (v) { return !!v; }) ? parts.join('|') : 'unknown|' + preference;
  }

  function adapterLabel(info, preference, index) {
    var detail = String(info.description || info.device || '').trim();
    var vendor = String(info.vendor || '').trim();
    if (!detail && vendor) detail = vendor + (info.architecture ? ' / ' + info.architecture : '');
    return 'GPU ' + index + ' · ' + (preference === 'low-power' ? '低功耗' : '高性能') + (detail ? ' · ' + detail : '');
  }

  async function scanWebGPU() {
    if (!navigator.gpu || typeof navigator.gpu.requestAdapter !== 'function') return [];
    var found = [];
    var keys = {};
    var preferences = ['high-performance', 'low-power'];
    for (var i = 0; i < preferences.length; i++) {
      var preference = preferences[i];
      try {
        var adapter = await navigator.gpu.requestAdapter({ powerPreference: preference });
        if (!adapter) continue;
        var info = await getAdapterInfo(adapter);
        var key = adapterKey(info, preference);
        if (keys[key]) continue;
        var entry = {
          id: 'webgpu:' + found.length,
          backend: 'webgpu',
          powerPreference: preference,
          key: key,
          info: info,
          label: ''
        };
        entry.label = adapterLabel(info, preference, found.length + 1) + ' · WebGPU';
        found.push(entry);
        keys[key] = true;
      } catch (e) {
        log('WebGPU ' + preference + ' 设备扫描失败：' + errorText(e));
      }
    }
    return found;
  }

  function scanWebGL() {
    try {
      var canvas = document.createElement('canvas');
      var gl = canvas.getContext('webgl2', { powerPreference: 'high-performance' }) ||
        canvas.getContext('webgl', { powerPreference: 'high-performance' });
      if (!gl) return [];
      var ext = gl.getExtension('WEBGL_debug_renderer_info');
      var renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
      var lose = gl.getExtension('WEBGL_lose_context');
      if (lose) lose.loseContext();
      return [{
        id: 'webgl:0', backend: 'webgl', powerPreference: 'high-performance',
        label: 'GPU · ' + String(renderer || '浏览器默认') + ' · WebGL'
      }];
    } catch (e) {
      log('WebGL 设备扫描失败：' + errorText(e));
      return [];
    }
  }

  function rebuildIndex() {
    deviceById = {};
    devices.forEach(function (device) { deviceById[device.id] = device; });
  }

  function renderDevices(preferred) {
    if (!deviceSelect || !backendSelect) return;
    var backend = backendSelect.value || 'webgl';
    var old = preferred || deviceSelect.value || 'auto';
    deviceSelect.innerHTML = '';
    function add(value, label) {
      var option = document.createElement('option');
      option.value = value;
      option.textContent = label;
      deviceSelect.appendChild(option);
    }
    add('auto', '自动选择');
    devices.forEach(function (device) {
      if (device.backend === backend || device.backend === 'cpu') add(device.id, device.label);
    });
    if (backend === 'cpu' && !deviceById.cpu) add('cpu', 'CPU');
    deviceSelect.value = old;
    if (deviceSelect.value !== old) deviceSelect.value = 'auto';
  }

  function scan() {
    if (scanPromise) return scanPromise;
    setStatus('正在扫描 GPU 与 CPU…');
    scanPromise = (async function () {
      var webgpu = await scanWebGPU();
      var webgl = scanWebGL();
      devices = webgpu.concat(webgl);
      devices.push({ id: 'cpu', backend: 'cpu', label: 'CPU · ' + (navigator.hardwareConcurrency || '?') + ' 逻辑核心' });
      rebuildIndex();
      renderDevices('auto');
      setStatus('已扫描：WebGPU ' + webgpu.length + ' · WebGL ' + webgl.length + ' · CPU 1');
      return devices.slice();
    })().catch(function (error) {
      devices = [{ id: 'cpu', backend: 'cpu', label: 'CPU' }];
      rebuildIndex();
      renderDevices('cpu');
      setStatus('GPU 扫描失败，可选择 CPU：' + errorText(error));
      return devices.slice();
    });
    return scanPromise;
  }

  function init(options) {
    backendSelect = typeof options.backend === 'string' ? document.getElementById(options.backend) : options.backend;
    deviceSelect = typeof options.device === 'string' ? document.getElementById(options.device) : options.device;
    statusEl = typeof options.status === 'string' ? document.getElementById(options.status) : options.status;
    logFn = options.onLog || logFn;
    if (backendSelect) backendSelect.addEventListener('change', function () { renderDevices('auto'); });
    return scan();
  }

  async function smokeTest() {
    var a = tf.tensor2d([[1, 2], [3, 4]]);
    var b = null;
    try {
      b = tf.matMul(a, a);
      var values = await b.data();
      if (values.length !== 4 || values[0] !== 7 || values[3] !== 22) throw new Error('算子冒烟结果不正确');
    } finally {
      a.dispose();
      if (b) b.dispose();
    }
  }

  async function activateStandard(name) {
    var ok = await tf.setBackend(name);
    await tf.ready();
    if (!ok && tf.getBackend() !== name) throw new Error('TFJS 未启用 ' + backendName(name));
    if (tf.getBackend() !== name) throw new Error('实际后端为 ' + (tf.getBackend() || '未知'));
    await smokeTest();
    return { backend: name, device: deviceById[name + ':0'] || (name === 'cpu' ? deviceById.cpu : null) || { id: name, label: backendName(name) } };
  }

  async function activateWebGPU(entry) {
    if (!navigator.gpu) throw new Error('当前浏览器不支持 WebGPU');
    var preference = entry ? entry.powerPreference : 'high-performance';
    var adapter = await navigator.gpu.requestAdapter({ powerPreference: preference });
    if (!adapter) throw new Error('未获取到 ' + preference + ' GPU 适配器');
    var info = await getAdapterInfo(adapter);
    if (entry && entry.key && adapterKey(info, preference) !== entry.key) {
      throw new Error('浏览器未返回扫描时选择的 GPU 适配器');
    }
    var requiredFeatures = [];
    if (adapter.features.has('timestamp-query')) requiredFeatures.push('timestamp-query');
    if (adapter.features.has('bgra8unorm-storage')) requiredFeatures.push('bgra8unorm-storage');
    var limits = adapter.limits;
    var device = await adapter.requestDevice({
      requiredFeatures: requiredFeatures,
      requiredLimits: {
        maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
        maxComputeWorkgroupsPerDimension: limits.maxComputeWorkgroupsPerDimension,
        maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
        maxBufferSize: limits.maxBufferSize,
        maxComputeWorkgroupSizeX: limits.maxComputeWorkgroupSizeX,
        maxComputeInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup
      }
    });
    var backend = new tf.WebGPUBackend(device, info);
    if (tf.getBackend() === 'webgpu') {
      await tf.setBackend('cpu');
      await tf.ready();
    }
    var previous = tf.findBackend('webgpu');
    if (previous && typeof previous.dispose === 'function') {
      try { previous.dispose(); } catch (e) {}
    }
    tf.removeBackend('webgpu');
    tf.registerBackend('webgpu', function () { return backend; }, 3);
    var ok = await tf.setBackend('webgpu');
    await tf.ready();
    if (!ok && tf.getBackend() !== 'webgpu') throw new Error('TFJS 未启用 WebGPU');
    await smokeTest();
    return {
      backend: 'webgpu',
      device: entry || { id: 'webgpu:auto', backend: 'webgpu', label: adapterLabel(info, preference, 1) + ' · WebGPU' }
    };
  }

  function attemptPlan(requestedBackend, selected) {
    var plan = [];
    function add(backend, device) {
      var id = backend + ':' + (device ? device.id : 'auto');
      if (!plan.some(function (item) { return item.key === id; })) plan.push({ key: id, backend: backend, device: device || null });
    }
    var target = selected ? selected.backend : requestedBackend;
    if (target === 'webgpu') {
      if (selected && selected.backend === 'webgpu') add('webgpu', selected);
      else {
        var first = devices.filter(function (d) { return d.backend === 'webgpu'; })[0];
        add('webgpu', first || null);
      }
      devices.forEach(function (d) { if (d.backend === 'webgpu') add('webgpu', d); });
      add('webgl', deviceById['webgl:0']);
      add('cpu', deviceById.cpu);
    } else if (target === 'webgl') {
      add('webgl', deviceById['webgl:0']);
      add('cpu', deviceById.cpu);
    } else {
      add('cpu', deviceById.cpu);
      add('webgl', deviceById['webgl:0']);
    }
    return plan;
  }

  async function activate(options) {
    await scan();
    options = options || {};
    var requestedBackend = options.backend || (backendSelect && backendSelect.value) || 'webgl';
    var selectedId = options.device || (deviceSelect && deviceSelect.value) || 'auto';
    var selected = selectedId === 'auto' ? null : deviceById[selectedId];
    if (selectedId !== 'auto' && !selected) log('所选设备已不在扫描结果中，将自动选择可用设备');
    var plan = attemptPlan(requestedBackend, selected);
    var errors = [];
    for (var i = 0; i < plan.length; i++) {
      var attempt = plan[i];
      var label = attempt.device ? attempt.device.label : backendName(attempt.backend) + ' · 自动选择';
      try {
        setStatus((i ? '正在回退到 ' : '正在启用 ') + label + '…');
        active = attempt.backend === 'webgpu' ? await activateWebGPU(attempt.device) : await activateStandard(attempt.backend);
        active.requestedBackend = requestedBackend;
        active.requestedDevice = selectedId;
        active.fellBack = i > 0;
        if (i > 0) {
          var message = '计算设备已自动回退到 ' + active.device.label + '；原因：' + errors.join('；');
          setStatus('实际：' + active.device.label + ' · 已回退');
          log(message);
        } else {
          setStatus('实际：' + active.device.label + ' · 算子验证通过');
          log('计算设备：' + active.device.label + ' · 算子验证通过');
        }
        return active;
      } catch (error) {
        errors.push(label + '：' + errorText(error));
      }
    }
    var failure = '没有可用计算设备：' + errors.join('；');
    setStatus(failure);
    log(failure);
    throw new Error(failure);
  }

  root.ComputeDevice = {
    init: init,
    scan: scan,
    activate: activate,
    getActive: function () { return active; },
    getDevices: function () { return devices.slice(); }
  };
})(window);
