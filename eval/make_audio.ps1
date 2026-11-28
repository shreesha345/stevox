# Synthesizes eval/cases.json speech with Windows SAPI into 16 kHz mono WAV files.
Add-Type -AssemblyName System.Speech
$cases = Get-Content "$PSScriptRoot\cases.json" -Raw | ConvertFrom-Json
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($c in $cases) {
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  $s.Rate = 1
  $s.SetOutputToWaveFile("$PSScriptRoot\audio\$($c.id).wav", $fmt)
  $s.Speak($c.speech)
  $s.Dispose()
  Write-Output "wrote $($c.id).wav"
}
