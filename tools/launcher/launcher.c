/* stevox.exe - starts the desktop app with the project's venv (no console window).
   Usage: stevox.exe [--tray] [--stop]   (arguments are passed through to stevox-app.pyw) */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

static const wchar_t *skip_argv0(const wchar_t *c) {
    if (*c == L'"') { c++; while (*c && *c != L'"') c++; if (*c) c++; }
    else { while (*c && *c != L' ' && *c != L'\t') c++; }
    while (*c == L' ' || *c == L'\t') c++;
    return c;
}

int WINAPI wWinMain(HINSTANCE h, HINSTANCE p, PWSTR cl, int show) {
    wchar_t dir[MAX_PATH], py[MAX_PATH], script[MAX_PATH], msg[1024];
    static wchar_t cmd[4096];
    DWORD n = GetModuleFileNameW(NULL, dir, MAX_PATH);
    if (!n || n >= MAX_PATH) return 1;
    wchar_t *slash = wcsrchr(dir, L'\\');
    if (slash) *slash = 0;
    swprintf(py, MAX_PATH, L"%s\\.venv\\Scripts\\pythonw.exe", dir);
    swprintf(script, MAX_PATH, L"%s\\stevox-app.pyw", dir);
    if (GetFileAttributesW(py) == INVALID_FILE_ATTRIBUTES || GetFileAttributesW(script) == INVALID_FILE_ATTRIBUTES) {
        swprintf(msg, 1024, L"stevox is not set up yet.\n\nRun setup.bat in:\n%s", dir);
        MessageBoxW(NULL, msg, L"stevox", MB_ICONWARNING | MB_OK);
        return 2;
    }
    const wchar_t *args = skip_argv0(GetCommandLineW());
    swprintf(cmd, 4096, L"\"%s\" \"%s\" %s", py, script, args);
    STARTUPINFOW si = { sizeof(si) };
    PROCESS_INFORMATION pi;
    if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, 0, NULL, dir, &si, &pi)) {
        swprintf(msg, 1024, L"Could not start stevox (error %lu).\n\n%s", GetLastError(), cmd);
        MessageBoxW(NULL, msg, L"stevox", MB_ICONERROR | MB_OK);
        return 3;
    }
    DWORD code = 0;
    if (wcsstr(args, L"--stop")) {           /* wait so scripts get the result */
        WaitForSingleObject(pi.hProcess, 20000);
        GetExitCodeProcess(pi.hProcess, &code);
    }
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    return (int)code;
}
