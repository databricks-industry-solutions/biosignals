# Windows setup (once, for either path)

[← ecg12-afib README](../README.md)

The [quickstart](quickstart.md) runs in bash. On Windows, run it in Ubuntu inside WSL (Windows
Subsystem for Linux), for Path 1 and Path 2 alike. Set it up once:

1. **Install WSL** ([Install WSL](https://learn.microsoft.com/en-us/windows/wsl/install)): open
   PowerShell **as administrator**, run `wsl --install -d Ubuntu`, and restart if asked.
2. **Open Ubuntu** from the Start menu and choose a Linux user name and password. Type every later
   command in this Ubuntu window.
3. **Install the tools inside Ubuntu,** following each page's **Linux** instructions
   ([quickstart Step 1](quickstart.md#step-1-install-the-tools-once)).
4. **Download the code into the Ubuntu home `~`,** not a Windows folder such as `/mnt/c/...`, which
   breaks `deploy.sh`:

   ```bash
   cd ~
   git clone https://github.com/databricks-industry-solutions/biosignals.git
   cd biosignals/projects/ecg12-afib
   ```

5. **Log in** ([quickstart Step 2](quickstart.md#step-2-log-in-to-your-workspace-once)). If no
   browser opens, copy the printed link into your Windows browser:

   ```bash
   databricks auth login --host https://<your-workspace-url> --profile <profile>
   ```

Then follow the quickstart from [Step 4](quickstart.md#step-4-find-your-catalog-and-warehouse), in
the Ubuntu window.

**WSL is required.** The commands don't run in PowerShell, and Git Bash is untested (it rewrites
`/...` paths unless `MSYS_NO_PATHCONV=1` is set:
[Git for Windows known issues](https://github.com/git-for-windows/build-extra/blob/main/ReleaseNotes.md#known-issues)).

**If `deploy.sh` stops with `bad interpreter` or `\r` errors:** the code was cloned into a Windows
folder. Clone it again in the Ubuntu home (step 4).
