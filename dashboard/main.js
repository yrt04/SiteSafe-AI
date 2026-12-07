const { app, BrowserWindow } = require('electron');
const path = require('path');
const { spawn, spawnSync } = require('child_process');
const http = require('http');
const net = require('net');
const fs = require('fs');

const WS_PORT = 8765;
const WS_READY_TIMEOUT_MS = 15000;
const WS_POLL_INTERVAL_MS = 150;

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

let mainWindow = null;
let pythonProcess = null;
let spawnedByElectron = false;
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
      return true;
    }
    if (pythonProcess && pythonProcess.exitCode !== null) {
      return false;
    }
    await new Promise((r) => setTimeout(r, WS_POLL_INTERVAL_MS));
  }
  return false;
}

async function ensurePythonServer() {
  if (await isPortListening(WS_PORT)) {
    console.log(`[Electron] Reusing existing WebSocket server on port ${WS_PORT}`);
    spawnedByElectron = false;
    return;
  }

  const repoRoot = path.resolve(__dirname, '..');
  const scriptPath = path.join(repoRoot, 'ws_server.py');
  const pythonExecutable = resolvePythonExecutable(repoRoot);

  console.log(`[Electron] Spawning backend: ${pythonExecutable} ${scriptPath}`);
  try {
    pythonProcess = spawn(pythonExecutable, [scriptPath], {
      cwd: repoRoot,
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
      windowsHide: true,
    });
    spawnedByElectron = true;

    pythonProcess.stdout.on('data', (chunk) => {
      process.stdout.write(chunk.toString());
    });
    pythonProcess.stderr.on('data', (chunk) => {
      process.stderr.write(chunk.toString());
    });
    pythonProcess.on('error', (err) => {
      console.error(`[Electron] Failed to launch Python backend: ${err.message}`);
    });
    pythonProcess.on('exit', (code, signal) => {
      console.log(`[Electron] Python backend exited (code=${code}, signal=${signal})`);
      pythonProcess = null;
    });

    const ready = await waitForWebSocketReady(WS_PORT);
    if (ready) {
      console.log(`[Electron] WebSocket server ready on ws://localhost:${WS_PORT}`);
    } else {
      console.warn('[Electron] WebSocket readiness timed out; opening UI in offline-reconnect mode.');
    }
  } catch (err) {
    console.error(`[Electron] Error spawning ws_server.py: ${err.message}`);
  }
}

function stopPythonServer() {
  if (!spawnedByElectron || !pythonProcess || !pythonProcess.pid) {
    return;
  }
  const pid = pythonProcess.pid;
  spawnedByElectron = false;
  pythonProcess = null;

  try {
    if (process.platform === 'win32') {
      // Terminate the full Python process tree on Windows so camera and port locks release immediately.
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

    staticServer = http.createServer((req, res) => {
      let reqPathname = '/';
      try {
        reqPathname = decodeURIComponent(new URL(req.url || '/', 'http://127.0.0.1').pathname);
      } catch {
        reqPathname = '/';
      }

      const relPath = reqPathname === '/' ? 'index.html' : reqPathname.replace(/^\/+/, '');
      let candidate = path.resolve(outDir, relPath);

      // Guard against directory traversal outside dashboard/out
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

function createWindow(port) {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1024,
    minHeight: 680,
    backgroundColor: '#0b0f17',
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
    },
    autoHideMenuBar: true,
    title: 'SiteSafe AI - Industrial PPE Command Center',
  });

  mainWindow.loadURL(`http://127.0.0.1:${port}`);

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

app.whenReady().then(async () => {
  const staticPort = await startStaticServer();
  await ensurePythonServer();
  createWindow(staticPort);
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
