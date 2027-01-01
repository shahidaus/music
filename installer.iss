[Setup]
AppName=AI Singing Studio
AppVersion=0.1
DefaultDirName={autopf}\AI Singing Studio
OutputBaseFilename=Setup_AI_Singing_Studio
OutputDir=output
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
[Files]
Source: "dist\AI_Singing_Studio\*"; DestDir: "{app}"; Flags: recursesubdirs
[Icons]
Name: "{autoprograms}\AI Singing Studio"; Filename: "{app}\AI_Singing_Studio.exe"
Name: "{autodesktop}\AI Singing Studio"; Filename: "{app}\AI_Singing_Studio.exe"
