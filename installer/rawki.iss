; Inno Setup script – builds RawKI-Setup.exe from dist\RawKI
;   iscc /DAppVersion=2.0.0 installer\rawki.iss
#ifndef AppVersion
  #define AppVersion "2.0.0"
#endif

[Setup]
AppId={{6B0B6B5E-5A55-4C7B-9C55-6A7D2B9E5E11}
AppName=RAW KI
AppVersion={#AppVersion}
AppPublisher=RAW KI
DefaultDirName={autopf}\RAW KI
DefaultGroupName=RAW KI
UninstallDisplayIcon={app}\RawKI.exe
OutputDir=..\dist
OutputBaseFilename=RawKI-Setup-{#AppVersion}
SetupIconFile=..\assets\icon.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; per-user install by default (no admin rights needed)
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesAssociations=yes

[Languages]
Name: "de"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "Symbol auf dem Desktop erstellen"; GroupDescription: "Zusätzlich:"
Name: "contextmenu"; Description: "Explorer-Kontextmenü „In RAW KI öffnen“ / „Mit RAW KI als JPG exportieren“"; GroupDescription: "Zusätzlich:"

[Files]
Source: "..\dist\RawKI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\RAW KI"; Filename: "{app}\RawKI.exe"
Name: "{group}\RAW KI deinstallieren"; Filename: "{uninstallexe}"
Name: "{autodesktop}\RAW KI"; Filename: "{app}\RawKI.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.arw\shell\RawKI"; ValueType: string; ValueName: "MUIVerb"; ValueData: "In RAW KI öffnen"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.arw\shell\RawKI"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.arw\shell\RawKI\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI.exe"" ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.arw\shell\RawKIExport"; ValueType: string; ValueName: "MUIVerb"; ValueData: "Mit RAW KI als JPG exportieren"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.arw\shell\RawKIExport"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.arw\shell\RawKIExport\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI-cli.exe"" --pause ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.dng\shell\RawKI"; ValueType: string; ValueName: "MUIVerb"; ValueData: "In RAW KI öffnen"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.dng\shell\RawKI"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.dng\shell\RawKI\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI.exe"" ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.dng\shell\RawKIExport"; ValueType: string; ValueName: "MUIVerb"; ValueData: "Mit RAW KI als JPG exportieren"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.dng\shell\RawKIExport"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.dng\shell\RawKIExport\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI-cli.exe"" --pause ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr3\shell\RawKI"; ValueType: string; ValueName: "MUIVerb"; ValueData: "In RAW KI öffnen"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr3\shell\RawKI"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr3\shell\RawKI\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI.exe"" ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr3\shell\RawKIExport"; ValueType: string; ValueName: "MUIVerb"; ValueData: "Mit RAW KI als JPG exportieren"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr3\shell\RawKIExport"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr3\shell\RawKIExport\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI-cli.exe"" --pause ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr2\shell\RawKI"; ValueType: string; ValueName: "MUIVerb"; ValueData: "In RAW KI öffnen"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr2\shell\RawKI"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr2\shell\RawKI\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI.exe"" ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr2\shell\RawKIExport"; ValueType: string; ValueName: "MUIVerb"; ValueData: "Mit RAW KI als JPG exportieren"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr2\shell\RawKIExport"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.cr2\shell\RawKIExport\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI-cli.exe"" --pause ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\RawKI"; ValueType: string; ValueName: "MUIVerb"; ValueData: "Ordner in RAW KI öffnen"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\RawKI"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\RawKI\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI.exe"" ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\RawKIExport"; ValueType: string; ValueName: "MUIVerb"; ValueData: "Alle RAWs mit RAW KI exportieren"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\RawKIExport"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\RawKI.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\RawKIExport\command"; ValueType: string; ValueName: ""; ValueData: """{app}\RawKI-cli.exe"" --pause ""%1"""; Tasks: contextmenu

[Run]
Filename: "{app}\RawKI.exe"; Description: "RAW KI jetzt starten"; Flags: nowait postinstall skipifsilent
