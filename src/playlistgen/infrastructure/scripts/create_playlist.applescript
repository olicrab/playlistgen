on run argv
    if (count of argv) < 1 then
        error "Ожидается путь к UTF-8 файлу со списком треков"
    end if
    set listPath to item 1 of argv
    -- do shell script historically turns LF into CR; `paragraphs` splits CR/LF/CRLF.
    set rawText to do shell script "/bin/cat " & quoted form of listPath
    set theLines to paragraphs of rawText

    set playlistName to ""
    set posixPaths to {}
    repeat with rawLine in theLines
        set theLine to rawLine as text
        if theLine is not "" then
            if playlistName is "" then
                set playlistName to theLine
            else
                copy theLine to the end of posixPaths
            end if
        end if
    end repeat

    if playlistName is "" then error "Пустое имя плейлиста"
    if (count of posixPaths) is 0 then error "Нет путей к трекам"

    tell application "Music" to launch
    delay 1

    tell application "Music"
        set finalName to playlistName
        set suffix to 2
        repeat while (exists user playlist finalName)
            set finalName to playlistName & " " & suffix
            set suffix to suffix + 1
        end repeat
        set targetPlaylist to make new user playlist with properties {name:finalName}
    end tell

    set addedCount to 0
    set failLines to ""

    repeat with posixPath in posixPaths
        set posixPath to posixPath as text
        try
            set macFile to POSIX file posixPath
            tell application "Music"
                add macFile to targetPlaylist
            end tell
            set addedCount to addedCount + 1
        on error errMsg
            set failLines to failLines & "FAIL" & tab & posixPath & tab & errMsg & linefeed
        end try
    end repeat

    return "OK" & tab & finalName & tab & (addedCount as text) & linefeed & failLines
end run
