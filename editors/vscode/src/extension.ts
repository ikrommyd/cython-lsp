import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import * as vscode from 'vscode';
import {
  LanguageClient,
  LanguageClientOptions,
  ServerOptions,
} from 'vscode-languageclient/node';

let client: LanguageClient | undefined;
let output: vscode.LogOutputChannel;

function workspaceFolder(): string {
  return vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? '';
}

function expand(p: string): string {
  p = p.trim();
  if (p === '~' || p.startsWith('~/')) {
    p = path.join(os.homedir(), p.slice(1));
  }
  return p.replace(/\$\{workspaceFolder\}/g, workspaceFolder());
}

function which(cmd: string): string | undefined {
  const exts = process.platform === 'win32'
    ? ['', ...(process.env.PATHEXT ?? '.EXE;.CMD;.BAT').split(';')]
    : [''];
  for (const dir of (process.env.PATH ?? '').split(path.delimiter)) {
    for (const ext of exts) {
      const candidate = path.join(dir, cmd + ext);
      try {
        if (fs.statSync(candidate).isFile()) {
          fs.accessSync(candidate, fs.constants.X_OK);
          return candidate;
        }
      } catch {
        // not here
      }
    }
  }
  return undefined;
}

/** The interpreter selected in the Python extension, if it is installed. */
async function selectedInterpreter(): Promise<string | undefined> {
  const ext = vscode.extensions.getExtension('ms-python.python');
  if (!ext) {
    return undefined;
  }
  try {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const api: any = ext.isActive ? ext.exports : await ext.activate();
    const folder = vscode.workspace.workspaceFolders?.[0]?.uri;
    const env = api?.environments?.getActiveEnvironmentPath?.(folder);
    return typeof env?.path === 'string' && env.path ? env.path : undefined;
  } catch {
    return undefined;
  }
}

async function start(): Promise<void> {
  const cfg = vscode.workspace.getConfiguration('cython-lsp');
  const python = expand(cfg.get<string>('python', '')) || (await selectedInterpreter());
  const extraArgs = cfg.get<string[]>('server.args', []);

  let command: string;
  let args: string[];
  const configured = expand(cfg.get<string>('server.path', ''));
  const onPath = which('cython-lsp');
  if (configured) {
    [command, args] = [configured, extraArgs];
  } else if (onPath) {
    [command, args] = [onPath, extraArgs];
  } else if (python) {
    [command, args] = [python, ['-m', 'cython_lsp', ...extraArgs]];
  } else {
    const msg = 'Cython LSP: no server found. Install it (`uv tool install <path to cython-lsp>`) '
      + 'or set "cython-lsp.server.path".';
    vscode.window.showErrorMessage(msg);
    output.appendLine(msg);
    return;
  }
  output.appendLine(`starting ${command} ${args.join(' ')}` + (python ? ` (python: ${python})` : ''));

  const serverOptions: ServerOptions = { command, args };
  const clientOptions: LanguageClientOptions = {
    documentSelector: [{ scheme: 'file', language: 'cython' }],
    initializationOptions: {
      python: python || undefined,
      extraPaths: cfg.get<string[]>('extraPaths', []).map(expand),
      lint: cfg.get<boolean>('lint', false),
    },
    outputChannel: output,
  };
  client = new LanguageClient('cython-lsp', 'Cython LSP', serverOptions, clientOptions);
  try {
    await client.start();
  } catch (err) {
    output.appendLine(`failed to start: ${err}`);
    vscode.window.showErrorMessage(`Cython LSP failed to start: ${err}`);
    client = undefined;
  }
}

async function stop(): Promise<void> {
  const c = client;
  client = undefined;
  if (c) {
    await c.stop().catch(() => undefined);
  }
}

async function restart(): Promise<void> {
  await stop();
  await start();
}

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  output = vscode.window.createOutputChannel('Cython LSP', { log: true });
  context.subscriptions.push(
    output,
    vscode.commands.registerCommand('cython-lsp.restart', restart),
    vscode.commands.registerCommand('cython-lsp.showOutput', () => output.show()),
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (['server', 'python', 'extraPaths', 'lint'].some((k) => e.affectsConfiguration(`cython-lsp.${k}`))) {
        void restart();
      }
    }),
  );
  await start();
}

export function deactivate(): Thenable<void> | undefined {
  return stop();
}
