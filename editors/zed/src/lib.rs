//! Zed extension: Cython language (tree-sitter-cython) plus the cython-lsp server.

use zed_extension_api::{self as zed, serde_json, settings::LspSettings, LanguageServerId, Result};

struct CythonExtension;

impl zed::Extension for CythonExtension {
    fn new() -> Self {
        CythonExtension
    }

    /// `lsp.cython-lsp.binary` from the settings, else `cython-lsp` on the
    /// project's PATH (Zed's shell environment for the worktree).
    fn language_server_command(
        &mut self,
        id: &LanguageServerId,
        worktree: &zed::Worktree,
    ) -> Result<zed::Command> {
        let mut env = worktree.shell_env();
        let binary = LspSettings::for_worktree(id.as_ref(), worktree)
            .ok()
            .and_then(|s| s.binary);
        let (path, args) = match binary {
            Some(b) => {
                if let Some(extra) = b.env {
                    env.extend(extra);
                }
                (b.path, b.arguments.unwrap_or_default())
            }
            None => (None, Vec::new()),
        };
        let command = match path.or_else(|| worktree.which("cython-lsp")) {
            Some(command) => command,
            None => {
                return Err("cython-lsp not found on PATH. Install it with \
                     `uv tool install <path to cython-lsp>`, or set \
                     lsp.cython-lsp.binary.path in your Zed settings."
                    .into())
            }
        };
        Ok(zed::Command { command, args, env })
    }

    /// `lsp.cython-lsp.initialization_options` (`python`, `extraPaths`).
    fn language_server_initialization_options(
        &mut self,
        id: &LanguageServerId,
        worktree: &zed::Worktree,
    ) -> Result<Option<serde_json::Value>> {
        Ok(LspSettings::for_worktree(id.as_ref(), worktree)
            .ok()
            .and_then(|s| s.initialization_options))
    }
}

zed::register_extension!(CythonExtension);
