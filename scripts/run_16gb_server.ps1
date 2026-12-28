param(
  [Parameter(Mandatory=$true)][string]$ModelPath,
  [int]$Ctx = 8192,
  [string]$Kv = "f16",
  [int]$Port = 8080,
  [string]$BindHost = "127.0.0.1"
)

$BinDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Server = Join-Path $BinDir "llama-server.exe"
if (-not (Test-Path $Server)) {
  $Server = Join-Path $BinDir "..\llama.cpp\build\bin\Release\llama-server.exe"
}

$ArgsList = @(
  "-m", $ModelPath,
  "-ngl", "999",
  "-sm", "none",
  "-fa", "on",
  "-ot", "per_layer_token_embd=CPU",
  "--load-mode", "none",
  "--lazy-mode", "off",
  "-c", "$Ctx",
  "--host", $BindHost,
  "--port", "$Port"
)
if ($Kv -ne "f16") {
  $ArgsList += @("-ctk", $Kv, "-ctv", $Kv)
}

& $Server @ArgsList
