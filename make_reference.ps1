param([Parameter(Mandatory)][string]$OutputPath, [Parameter(Mandatory)][int]$Preset)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voices = @($synth.GetInstalledVoices() | Where-Object Enabled | ForEach-Object VoiceInfo |
        Sort-Object @{Expression = {if ($_.Culture.Name -like 'zh*') {0} else {1}}}, Name)
    if (!$voices.Count) { throw 'No Windows desktop voice is installed. Add WAV references in voices/.' }
    $voice = $voices[$Preset % $voices.Count]
    $variant = [math]::Floor($Preset / $voices.Count)
    $pitch = @(0,-18,15,-10,9,-23,20,-5,5)[$variant % 9]
    $rate = @(0,-8,8,-14,14)[[math]::Floor($variant / 9) % 5]
    $phrase = 'The morning light crossed the window. I opened my book and began reading aloud.'
    if ($voice.Culture.Name -like 'zh*') {
        $phrase = -join ([char[]]@(0x65e9,0x6668,0x7684,0x9633,0x5149,0x7167,0x8fdb,0x7a97,0x53e3,0x3002,0x6211,0x6253,0x5f00,0x4e66,0x672c,0xff0c,0x5f00,0x59cb,0x8f7b,0x58f0,0x6717,0x8bfb,0x3002))
    }
    $synth.SelectVoice($voice.Name)
    $synth.SetOutputToWaveFile($OutputPath)
    $p = $pitch.ToString('+0;-0;+0')
    $r = $rate.ToString('+0;-0;+0')
    $xml = "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='$($voice.Culture.Name)'><prosody pitch='$p%' rate='$r%'>$phrase</prosody></speak>"
    $synth.SpeakSsml($xml)
} finally {
    $synth.Dispose()
}
