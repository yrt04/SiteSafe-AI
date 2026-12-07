const { app, BrowserWindow } = require('electron');
const path = require('path');
const { spawn, spawnSync } = require('child_process');
const http = require('http');
const net = require('net');
const fs = require('fs');

const WS_PORT = 8765;
const WS_READY_TIMEOUT_MS = 25000;
const WS_POLL_INTERVAL_MS = 150;

const ICON_ICO = path.join(__dirname, 'assets', 'icon.ico');
const ICON_PNG = path.join(__dirname, 'assets', 'icon.png');
const APP_ICON = fs.existsSync(ICON_ICO) ? ICON_ICO : ICON_PNG;

if (process.platform === 'win32') {
  app.setAppUserModelId('com.kfu.sitesafeai');
}

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain; charset=utf-8',
};

let splashWindow = null;
let mainWindow = null;
let pythonProcess = null;
let spawnedByElectron = false;
let pythonLogFd = null;
let pythonLogPath = '';
let staticServer = null;

function resolvePythonExecutable(repoRoot) {
  const candidates = [
    path.join(repoRoot, 'venv', 'Scripts', 'python.exe'),
    path.join(repoRoot, '.venv', 'Scripts', 'python.exe'),
    path.join(repoRoot, 'venv', 'bin', 'python'),
    path.join(repoRoot, '.venv', 'bin', 'python'),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return process.platform === 'win32' ? 'python' : 'python3';
}

function updateSplashStatus(text) {
  if (!splashWindow || splashWindow.isDestroyed()) return;
  splashWindow.webContents
    .executeJavaScript(`window.setSplashStatus && window.setSplashStatus(${JSON.stringify(text)});`)
    .catch(() => {});
}

function showSplashError(text) {
  if (!splashWindow || splashWindow.isDestroyed()) return;
  splashWindow.webContents
    .executeJavaScript(`window.setSplashError && window.setSplashError(${JSON.stringify(text)});`)
    .catch(() => {});
}

function createSplashWindow() {
  splashWindow = new BrowserWindow({
    width: 460,
    height: 300,
    frame: false,
    transparent: false,
    backgroundColor: '#0b1120',
    alwaysOnTop: true,
    resizable: false,
    maximizable: false,
    minimizable: false,
    center: true,
    show: true,
    icon: APP_ICON,
    title: 'SiteSafe AI',
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
    },
  });

  splashWindow.loadFile(path.join(__dirname, 'splash.html'));

  splashWindow.on('closed', () => {
    splashWindow = null;
    if (!mainWindow) {
      stopPythonServer();
      app.quit();
    }
  });
}

function isPortListening(port, host = '127.0.0.1') {
  return new Promise((resolve) => {
    const socket = new net.Socket();
    let settled = false;

    const finish = (open) => {
      if (!settled) {
        settled = true;
        socket.destroy();
        resolve(open);
      }
    };

    socket.setTimeout(400);
    socket.once('connect', () => finish(true));
    socket.once('timeout', () => finish(false));
    socket.once('error', () => finish(false));
    socket.connect(port, host);
  });
}

async function waitForWebSocketReady(port, timeoutMs = WS_READY_TIMEOUT_MS) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await isPortListening(port)) {
      return { ok: true };
    }
    if (pythonProcess && pythonProcess.exitCode !== null) {
      return { ok: false, reason: `Backend exited early (code ${pythonProcess.exitCode}).` };
    }
    await new Promise((r) => setTimeout(r, WS_POLL_INTERVAL_MS));
  }
  return { ok: false, reason: 'Timed out waiting 25s for ws_server.py on port 8765.' };
}

function readBackendLogTail() {
  if (!pythonLogPath || !fs.existsSync(pythonLogPath)) return '';
  try {
    const lines = fs.readFileSync(pythonLogPath, 'utf-8').trim().split(/\r?\n/).filter(Boolean);
    return lines.slice(-2).join(' | ');
  } catch {
    return '';
  }
}

function closeLogFd() {
  if (pythonLogFd !== null) {
    try {
      fs.closeSync(pythonLogFd);
    } catch {
      // Ignore close error
    }
    pythonLogFd = null;
  }
}

async function ensurePythonServer() {
  if (await isPortListening(WS_PORT)) {
    updateSplashStatus('Connected to active Local Edge AI Engine...');
    spawnedByElectron = false;
    return { ok: true };
  }

  const repoRoot = path.resolve(__dirname, '..');
  const scriptPath = path.join(repoRoot, 'ws_server.py');
  if (!fs.existsSync(scriptPath)) {
    return { ok: false, reason: `Backend script not found: ${scriptPath}` };
  }

  const pythonExecutable = resolvePythonExecutable(repoRoot);
  const logsDir = path.join(repoRoot, 'logs');
  fs.mkdirSync(logsDir, { recursive: true });
  pythonLogPath = path.join(logsDir, 'ws_server.log');

  try {
    pythonLogFd = fs.openSync(pythonLogPath, 'w');
  } catch {
    pythonLogFd = null;
  }

  updateSplashStatus('Initializing Local Edge AI Engine (CUDA)...');

  try {
    const stdioCfg = pythonLogFd !== null ? ['ignore', pythonLogFd, pythonLogFd] : 'ignore';
    pythonProcess = spawn(pythonExecutable, [scriptPath], {
      cwd: repoRoot,
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
      windowsHide: true,
      stdio: stdioCfg,
    });
    spawnedByElectron = true;

    let spawnError = null;
    pythonProcess.on('error', (err) => {
      spawnError = err;
    });
    pythonProcess.on('exit', () => {
      closeLogFd();
    });

    const readiness = await waitForWebSocketReady(WS_PORT, WS_READY_TIMEOUT_MS);
    if (spawnError) {
      return { ok: false, reason: `Failed to execute Python (${spawnError.message}).` };
    }
    if (!readiness.ok) {
      const tail = readBackendLogTail();
      return {
        ok: false,
        reason: tail ? `${readiness.reason} (${tail})` : readiness.reason,
      };
    }
    return { ok: true };
  } catch (err) {
    closeLogFd();
    return { ok: false, reason: `Failed to start ws_server.py: ${err.message}` };
  }
}

function stopPythonServer() {
  closeLogFd();
  if (!spawnedByElectron || !pythonProcess || !pythonProcess.pid) {
    return;
  }
  const pid = pythonProcess.pid;
  spawnedByElectron = false;
  pythonProcess = null;

  try {
    if (process.platform === 'win32') {
      spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true });
    } else {
      process.kill(pid, 'SIGTERM');
    }
  } catch {
    // Process already exited
  }
}

function startStaticServer() {
  return new Promise((resolve, reject) => {
    const outDir = path.resolve(__dirname, 'out');
    const indexHtml = path.join(outDir, 'index.html');
    if (!fs.existsSync(indexHtml)) {
      reject(new Error("Static UI build missing (dashboard/out/index.html). Run 'npm run build' in dashboard/."));
      return;
    }

    staticServer = http.createServer((req, res) => {
      let reqPathname = '/';
      try {
        reqPathname = decodeURIComponent(new URL(req.url || '/', 'http://127.0.0.1').pathname);
      } catch {
        reqPathname = '/';
      }

      const relPath = reqPathname === '/' ? 'index.html' : reqPathname.replace(/^\/+/, '');
      let candidate = path.resolve(outDir, relPath);

      if (!candidate.startsWith(outDir + path.sep) && candidate !== outDir) {
        res.writeHead(403);
        res.end('Forbidden');
        return;
      }

      if (fs.existsSync(candidate) && fs.statSync(candidate).isDirectory()) {
        candidate = path.join(candidate, 'index.html');
      } else if (!fs.existsSync(candidate) && fs.existsSync(`${candidate}.html`)) {
        candidate = `${candidate}.html`;
      }

      fs.readFile(candidate, (err, content) => {
        if (err) {
          res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end('Not Found');
          return;
        }
        const ext = path.extname(candidate).toLowerCase();
        const contentType = MIME_TYPES[ext] || 'application/octet-stream';
        res.writeHead(200, { 'Content-Type': contentType });
        res.end(content);
      });
    });

    staticServer.once('error', reject);
    staticServer.listen(0, '127.0.0.1', () => {
      resolve(staticServer.address().port);
    });
  });
}

function createMainWindow(port) {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1024,
    minHeight: 680,
    show: false,
    backgroundColor: '#0b0f17',
    icon: APP_ICON,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
    },
    autoHideMenuBar: true,
    title: 'SiteSafe AI - Industrial PPE Command Center',
  });

  mainWindow.once('ready-to-show', () => {
    if (splashWindow && !splashWindow.isDestroyed()) {
      splashWindow.destroy();
      splashWindow = null;
    }
    mainWindow.maximize();
    mainWindow.show();
    mainWindow.focus();
  });

  mainWindow.loadURL(`http://127.0.0.1:${port}`);

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

app.whenReady().then(async () => {
  createSplashWindow();

  let staticPort;
  try {
    staticPort = await startStaticServer();
  } catch (err) {
    showSplashError(err.message);
    return;
  }

  const backendStatus = await ensurePythonServer();
  if (!backendStatus.ok) {
    stopPythonServer();
    showSplashError(backendStatus.reason || 'Failed to start ws_server.py within 25 seconds.');
    return;
  }

  updateSplashStatus('Loading Command Center workspace...');
  createMainWindow(staticPort);
});

app.on('window-all-closed', () => {
  stopPythonServer();
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('before-quit', () => {
  stopPythonServer();
  if (staticServer) {
    staticServer.close();
    staticServer = null;
  }
});
