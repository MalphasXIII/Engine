// Opens the interface on the local server that already runs, if there is one: that server is left alone
// when the interface closes, others may use it. Otherwise starts one without a console, and stops it
// when the interface closes. The job object also stops it if this program is killed.
// Usage: kroll-launch.exe <name> <server command line, or - to never start one> <interface command line>
//        kroll-launch.exe charger [muet]     loads the engine: starts the server named in moteur.txt, which stays
//        kroll-launch.exe decharger [muet]   unloads it: stops that server, which gives back its memory
// moteur.txt, beside this program, holds the command line of the server. With "muet" nothing is shown
// and nothing is asked; the exit code says it all: 0 done, 1 failed, 2 wrong usage.
#include <winsock2.h>
#include <windows.h>
#include <iphlpapi.h>
#include <shellapi.h>
#include <tlhelp32.h>
#include <winhttp.h>

#include <algorithm>
#include <string>
#include <vector>

static int fail(const std::wstring& what) {
    const DWORD code = GetLastError();
    MessageBoxW(nullptr, (what + L"\nErreur Windows " + std::to_wstring(code) + L".").c_str(), L"Kroll Engine", MB_ICONERROR);
    return 1;
}

static bool start(const wchar_t* command, DWORD flags, PROCESS_INFORMATION& out, HANDLE log = nullptr) {
    std::wstring line = command;
    STARTUPINFOW si{};
    si.cb = sizeof si;
    if (log) si.dwFlags = STARTF_USESTDHANDLES, si.hStdOutput = si.hStdError = log;
    return CreateProcessW(nullptr, line.data(), nullptr, nullptr, log != nullptr, flags, nullptr, nullptr, &si, &out);
}

// %LOCALAPPDATA%\\KrollEngine\\<name>.log, inheritable; the previous one is kept as .old past 1 MiB.
// Null when it cannot be opened: the program works without it.
static HANDLE open_log(const wchar_t* name) {
    wchar_t base[MAX_PATH];
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
    if (!n || n >= MAX_PATH) return nullptr;
    const std::wstring folder = std::wstring(base) + L"\\KrollEngine", file = folder + L"\\" + name + L".log";
    CreateDirectoryW(folder.c_str(), nullptr);
    WIN32_FILE_ATTRIBUTE_DATA info{};
    if (GetFileAttributesExW(file.c_str(), GetFileExInfoStandard, &info) && (info.nFileSizeHigh || info.nFileSizeLow > (1u << 20)))
        MoveFileExW(file.c_str(), (file + L".old").c_str(), MOVEFILE_REPLACE_EXISTING);
    SECURITY_ATTRIBUTES inherit{sizeof inherit, nullptr, TRUE};
    const HANDLE h = CreateFileW(file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    return h == INVALID_HANDLE_VALUE ? nullptr : h;
}

// Processes of this session with this program name.
static std::vector<DWORD> running(const std::wstring& program) {
    std::vector<DWORD> found;
    const HANDLE all = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (all == INVALID_HANDLE_VALUE) return found;
    PROCESSENTRY32W entry{};
    entry.dwSize = sizeof entry;
    for (BOOL more = Process32FirstW(all, &entry); more; more = Process32NextW(all, &entry))
        if (!_wcsicmp(entry.szExeFile, program.c_str())) found.push_back(entry.th32ProcessID);
    CloseHandle(all);
    return found;
}

// Port on 127.0.0.1 where one of these processes listens, the wanted one first; 0 if none.
static unsigned short listening(const std::vector<DWORD>& processes, unsigned short wanted) {
    std::vector<char> buffer;
    DWORD size = 0, result = ERROR_INSUFFICIENT_BUFFER;
    for (int i = 0; i < 5 && result == ERROR_INSUFFICIENT_BUFFER; ++i) {
        buffer.resize(size + 1024);
        size = static_cast<DWORD>(buffer.size());
        result = GetExtendedTcpTable(buffer.data(), &size, TRUE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0);
    }
    if (result != NO_ERROR) return 0;
    const auto& table = *reinterpret_cast<const MIB_TCPTABLE_OWNER_PID*>(buffer.data());
    unsigned short port = 0;
    for (DWORD i = 0; i < table.dwNumEntries; ++i) {
        const auto& row = table.table[i];
        if (row.dwLocalAddr != 0x0100007f || std::find(processes.begin(), processes.end(), row.dwOwningPid) == processes.end()) continue;
        const auto p = static_cast<unsigned short>((row.dwLocalPort & 0xff) << 8 | (row.dwLocalPort >> 8 & 0xff));
        if (p == wanted) return p;
        if (!port) port = p;
    }
    return port;
}

// First word of a command line without its folder.
static std::wstring program_of(const std::wstring& command) {
    int count = 0;
    wchar_t** words = CommandLineToArgvW(command.c_str(), &count);
    const std::wstring path = words && count ? words[0] : L"";
    LocalFree(words);
    return path.substr(path.find_last_of(L"\\/") + 1);
}

// Brings forward the window of this interface program, if it is open.
static bool show_open(const std::wstring& command) {
    int count = 0;
    wchar_t** words = CommandLineToArgvW(command.c_str(), &count);
    const std::wstring path = words && count ? words[0] : L"";
    LocalFree(words);
    for (HWND window = nullptr; (window = FindWindowExW(nullptr, window, L"KrollEngineWindow", nullptr));) {
        DWORD id = 0;
        GetWindowThreadProcessId(window, &id);
        const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, id);
        wchar_t image[1024];
        DWORD size = 1024;
        const bool same = process && QueryFullProcessImageNameW(process, 0, image, &size) && !_wcsicmp(image, path.c_str());
        if (process) CloseHandle(process);
        if (!same) continue;
        if (IsIconic(window)) ShowWindow(window, SW_RESTORE);
        SetForegroundWindow(window);
        return true;
    }
    return false;
}

// First word of a command line: the path of the program.
static std::wstring path_of(const std::wstring& command) {
    int count = 0;
    wchar_t** words = CommandLineToArgvW(command.c_str(), &count);
    const std::wstring path = words && count ? words[0] : L"";
    LocalFree(words);
    return path;
}

// Those of these processes that run exactly this file: another engine can have the same name.
static std::vector<DWORD> of_file(const std::vector<DWORD>& processes, const std::wstring& path) {
    std::vector<DWORD> same;
    for (const DWORD id : processes) {
        const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, id);
        wchar_t image[1024];
        DWORD size = 1024;
        if (process && QueryFullProcessImageNameW(process, 0, image, &size) && !_wcsicmp(image, path.c_str())) same.push_back(id);
        if (process) CloseHandle(process);
    }
    return same;
}

static int say(bool silent, int code, const wchar_t* text) {
    if (!silent) MessageBoxW(nullptr, text, L"Kroll Engine", MB_SETFOREGROUND | (code ? MB_ICONERROR : MB_ICONINFORMATION));
    return code;
}

// Command line of the server, first line of moteur.txt beside this program; empty if there is none.
static std::wstring server_line() {
    wchar_t self[1024];
    const DWORD n = GetModuleFileNameW(nullptr, self, 1024);
    if (!n || n >= 1024) return {};
    std::wstring file = self;
    file = file.substr(0, file.find_last_of(L"\\/") + 1) + L"moteur.txt";
    const HANDLE h = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    char bytes[4096];
    DWORD size = 0;
    const BOOL ok = ReadFile(h, bytes, sizeof bytes, &size, nullptr);
    CloseHandle(h);
    if (!ok || !size) return {};
    std::string text(bytes, size);
    if (text.starts_with("\xef\xbb\xbf")) text.erase(0, 3);
    text = text.substr(0, text.find_first_of("\r\n"));
    std::wstring line(text.size() + 1, L'\0');
    line.resize(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), line.data(), static_cast<int>(line.size()))));
    return line;
}

// True if the server says that it is at rest. An answer that does not come counts as busy.
static bool at_rest(unsigned short port) {
    std::string body;
    const HINTERNET session = WinHttpOpen(L"kroll-launch", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0);
    const HINTERNET host = session ? WinHttpConnect(session, L"127.0.0.1", port, 0) : nullptr;
    const HINTERNET ask = host ? WinHttpOpenRequest(host, L"GET", L"/metrics", nullptr, nullptr, nullptr, 0) : nullptr;
    if (ask) {
        WinHttpSetTimeouts(ask, 2000, 2000, 3000, 3000);
        if (WinHttpSendRequest(ask, nullptr, 0, nullptr, 0, 0, 0) && WinHttpReceiveResponse(ask, nullptr)) {
            char part[4096];
            DWORD n = 0;
            while (body.size() < (1u << 20) && WinHttpReadData(ask, part, sizeof part, &n) && n) body.append(part, n);
        }
    }
    for (const HINTERNET h : {ask, host, session})
        if (h) WinHttpCloseHandle(h);
    return body.find("\"state\":\"idle\"") != std::string::npos || body.find("\"state\":\"error\"") != std::string::npos;
}

static int load(bool silent) {
    const std::wstring line = server_line();
    if (line.empty()) return say(silent, 1, L"Le fichier moteur.txt manque : je ne sais pas quel moteur charger.");
    // Two clicks in a row must not start two servers.
    const HANDLE once = CreateMutexW(nullptr, FALSE, L"Local\\KrollLaunch.charger");
    if (once) WaitForSingleObject(once, 10000);
    const auto others = running(program_of(line));
    if (!of_file(others, path_of(line)).empty()) return say(silent, 0, L"Le moteur est déjà chargé, ou en cours de chargement.");
    if (!others.empty()) return say(silent, 1, L"Un autre moteur Kroll Engine tourne déjà. Ferme-le d'abord : deux modèles ne tiennent pas en mémoire.");
    // A program that ignores Ctrl+C would pass that on to the server.
    SetConsoleCtrlHandler(nullptr, FALSE);
    PROCESS_INFORMATION server{};
    const HANDLE log = open_log(L"serveur");
    // Out of the job of whoever asked, if there is one, so that the server outlives it.
    if (!start(line.c_str(), CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB, server, log) && !start(line.c_str(), CREATE_NO_WINDOW, server, log))
        return silent ? 1 : fail(L"Le moteur ne démarre pas.");
    if (WaitForSingleObject(server.hProcess, 1500) == WAIT_OBJECT_0)
        return say(silent, 1, L"Le moteur s'est arrêté tout de suite. Le détail est dans %LOCALAPPDATA%\\KrollEngine\\serveur.log.");
    return say(silent, 0, L"Le moteur se charge. Il répondra dans une minute environ.");
}

static int unload(bool silent) {
    const std::wstring line = server_line();
    if (line.empty()) return say(silent, 1, L"Le fichier moteur.txt manque : je ne sais pas quel moteur décharger.");
    const auto named = running(program_of(line));
    const auto servers = of_file(named, path_of(line));
    if (servers.empty() && !named.empty()) return say(silent, 1, L"C'est un autre moteur Kroll Engine qui tourne. Ferme-le avec sa propre fenêtre.");
    if (servers.empty()) return say(silent, 0, L"Le moteur n'est pas chargé.");
    if (!silent) {
        const unsigned short port = listening(servers, 0);
        if ((!port || !at_rest(port)) &&
            MessageBoxW(nullptr, L"Le moteur est en train de travailler, peut-être pour Hermes.\n\nLe décharger coupera cette réponse. Continuer ?", L"Kroll Engine", MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_SETFOREGROUND) != IDYES)
            return 0;
    }
    bool all = true;
    for (const DWORD id : servers) {
        const HANDLE process = OpenProcess(SYNCHRONIZE | PROCESS_TERMINATE, FALSE, id);
        if (!process) {
            all = false;
            continue;
        }
        // Ctrl+C lets the server close its answers and save what it learned. The last
        // resort, after twenty seconds, frees the memory all the same.
        bool gone = false;
        if (FreeConsole(), AttachConsole(id)) {
            SetConsoleCtrlHandler(nullptr, TRUE);
            // Only on a console of its own: Ctrl+C reaches every program of a console.
            DWORD sharing[3];
            gone = GetConsoleProcessList(sharing, 3) == 2 && GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0) && WaitForSingleObject(process, 20000) == WAIT_OBJECT_0;
            FreeConsole();
        }
        if (!gone && TerminateProcess(process, 1)) gone = WaitForSingleObject(process, 10000) == WAIT_OBJECT_0;
        all = all && gone;
        CloseHandle(process);
    }
    return all ? say(silent, 0, L"Le moteur est déchargé. La RAM et la mémoire de la carte sont libres.") : say(silent, 1, L"Le moteur n'a pas pu être arrêté.");
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    int count = 0;
    wchar_t** args = CommandLineToArgvW(GetCommandLineW(), &count);
    if (args && (count == 2 || count == 3)) {
        const bool silent = count == 3 && !wcscmp(args[2], L"muet");
        if (count == 2 || silent) {
            if (!wcscmp(args[1], L"charger")) return load(silent);
            if (!wcscmp(args[1], L"decharger")) return unload(silent);
        }
    }
    if (!args || count != 4) {
        MessageBoxW(nullptr, L"Utilisation : kroll-launch.exe charger, decharger, ou nom serveur interface", L"Kroll Engine", MB_ICONERROR);
        return 2;
    }
    CreateMutexW(nullptr, FALSE, (std::wstring(L"Local\\KrollLaunch.") + args[1]).c_str());
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        if (!show_open(args[3])) MessageBoxW(nullptr, L"Ce programme est déjà ouvert.", L"Kroll Engine", MB_ICONINFORMATION);
        return 0;
    }
    if (show_open(args[3])) return 0;
    const bool never = !wcscmp(args[2], L"-");
    std::wstring interface_line = args[3];
    const std::wstring prefix = L"http://127.0.0.1:";
    const size_t url = interface_line.find(prefix);
    const size_t digits = url == std::wstring::npos ? url : url + prefix.size();
    const auto wanted = static_cast<unsigned short>(url == std::wstring::npos ? 0 : _wtoi(interface_line.c_str() + digits));
    const auto servers = running(never ? L"kroll-engine.exe" : program_of(args[2]));
    if (never || !servers.empty()) {
        // A server that has just started may not listen yet. A second one is never started beside it:
        // two models do not fit in memory. The interface keeps trying its address.
        unsigned short port = listening(servers, wanted);
        for (int i = 0; !port && !servers.empty() && i < 20; ++i) {
            Sleep(250);
            port = listening(servers, wanted);
        }
        if (port && url != std::wstring::npos) {
            size_t end = digits;
            while (end < interface_line.size() && iswdigit(interface_line[end])) ++end;
            interface_line.replace(digits, end - digits, std::to_wstring(port));
        }
        PROCESS_INFORMATION guest{};
        if (!start(interface_line.c_str(), 0, guest)) return fail(L"L'interface ne démarre pas.");
        WaitForSingleObject(guest.hProcess, INFINITE);
        return 0;
    }
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof limit)) return fail(L"Préparation impossible.");
    PROCESS_INFORMATION server{}, ui{};
    if (!start(args[2], CREATE_NO_WINDOW | CREATE_SUSPENDED, server, open_log(args[1]))) return fail(L"Le serveur local ne démarre pas.");
    if (!AssignProcessToJobObject(job, server.hProcess)) {
        TerminateProcess(server.hProcess, 1);
        return fail(L"Le serveur local ne démarre pas.");
    }
    ResumeThread(server.hThread);
    if (WaitForSingleObject(server.hProcess, 700) == WAIT_OBJECT_0) {
        MessageBoxW(nullptr, L"Le serveur local s'est arrêté tout de suite. Le port est peut-être déjà utilisé.", L"Kroll Engine", MB_ICONERROR);
        return 1;
    }
    if (!start(interface_line.c_str(), 0, ui)) return fail(L"L'interface ne démarre pas.");
    WaitForSingleObject(ui.hProcess, INFINITE);
    // Ctrl+C on the hidden console of the server lets it save what it learned. Closing the job handle
    // stops it if it does not answer.
    if (AttachConsole(server.dwProcessId)) {
        SetConsoleCtrlHandler(nullptr, TRUE);
        if (GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0)) WaitForSingleObject(server.hProcess, 15000);
        FreeConsole();
    }
    return 0;
}
