# So sánh prefill từng token, Step B và đường mới trên cùng chuỗi đầu vào.
param(
  [string]$Exe = '',
  [string]$Model = 'C:/Users/ADMIN/models/Qwen4-35B-A3B-Q4_K_M.gguf',
  [Parameter(Mandatory=$true)][string]$Ids,
  [string]$Ram = '24GiB',
  [ValidateRange(1,65535)][int]$MaxNew = 8,
  [int]$Ctx = 4352,
  [int]$Vocab = 0,
  [ValidateRange(0,7)][int]$DenseStage = 7,
  [int]$ExpertCap = 0,
  [string]$KeepDir = '',
  [switch]$SweepStages,
  [string]$MaxKL = '0.0005'
)
if ($Exe -eq '') { $Exe = Join-Path $PSScriptRoot '..\target\release\llmk.exe' }
$check = Join-Path $PSScriptRoot 'prefill_check.py'
$promptIds = (Get-Content -LiteralPath $Ids -Raw -ErrorAction Stop).Trim() -split '[,\s]+'
$promptLength = $promptIds.Length
if ($promptLength + $MaxNew - 1 -gt $Ctx) { throw "Context không đủ cho số bước cần kiểm" }
if ($SweepStages -and (!$KeepDir -or $ExpertCap -le 0)) { throw 'Quét stage cần -KeepDir và -ExpertCap dương' }
$tmp = if ($KeepDir) { $KeepDir } else { Join-Path ([IO.Path]::GetTempPath()) ("llmk-" + [guid]::NewGuid()) }
New-Item -ItemType Directory -Path $tmp -ErrorAction Stop | Out-Null
$saved = @(Get-ChildItem Env:LLMK_*)

function Invoke-PrefillCheck([string]$Tag, [hashtable]$Options) {
  Get-ChildItem Env:LLMK_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
  foreach ($k in $Options.Keys) { Set-Item "Env:$k" $Options[$k] }
  if ($ExpertCap -gt 0) { $env:LLMK_GPU_EXPERT_CAP = "$ExpertCap" }
  $dump = Join-Path $tmp "$Tag.bin"
  $env:LLMK_LOGITS_DUMP = $dump
  Write-Host "$Tag start $(Get-Date -Format o)"
  $out = & $Exe bench --model $Model --ids-file $Ids --ctx $Ctx --max-new $MaxNew --ram $Ram --gpu --json 2>&1 | ForEach-Object { $_.ToString() }
  if ($KeepDir) {
    $out | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $tmp "$Tag.log")
    "exit=$LASTEXITCODE" | Write-Host
  }
  if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $dump)) { throw "Bench $Tag thất bại. $($out | Select-Object -Last 2)" }
  $slots = [regex]::Match(($out -join ' '), '(\d+) slot expert').Groups[1].Value
  if ($ExpertCap -gt 0 -and [int]$slots -ne $ExpertCap) { throw "Chỉ cấp được $slots slot ở $Tag" }
  $generated = [regex]::Match(($out -join ' '), '"token_ids":\[([^\]]*)\]').Groups[1].Value -split ','
  if ($generated.Length -ne ($promptLength + $MaxNew)) { throw "Thiếu ID $Tag" }
  if (($generated[0..($promptLength-1)] -join ',') -ne ($promptIds -join ',')) { throw "Sai prompt $Tag" }
  $bytes = (Get-Item -LiteralPath $dump).Length
  if (!$bytes -or $bytes % (4*$MaxNew)) { throw "Kích thước logits $Tag không hợp lệ" }
  Write-Host "$Tag   $(($out | Select-String 'prefill: ').Line)"
  # Hai bản sao prompt 4K vượt giới hạn dòng lệnh Windows. Chỉ so ID phần sinh.
  [pscustomobject]@{ Dump = $dump; Ids = ($generated | Select-Object -Last $MaxNew) -join ','; Width = $bytes / (4*$MaxNew) }
}

$failed = $false
try {
  $exact = Invoke-PrefillCheck 'exact' @{ LLMK_PREFILL_BATCH = '1' }
  $base = Invoke-PrefillCheck 'base' @{ LLMK_GPU_DENSE_STAGE = '0' }
  $opt = Invoke-PrefillCheck 'opt' @{ LLMK_GPU_DENSE_STAGE = "$DenseStage" }
  $repeat = Invoke-PrefillCheck 'repeat' @{ LLMK_GPU_DENSE_STAGE = "$DenseStage" }
  if ($Vocab -le 0) { $Vocab = [int]$exact.Width }
  foreach ($result in @($exact,$base,$opt,$repeat)) {
    if ($result.Width -ne $Vocab) { throw 'Vocab không khớp' }
  }
  $same = ($opt.Ids -eq $repeat.Ids) -and ((Get-FileHash $opt.Dump).Hash -eq (Get-FileHash $repeat.Dump).Hash)
  Write-Host "Lặp lại trùng ID và logits từng byte = $same"
  if (!$same) { $failed = $true }
  foreach ($baseline in @($base,$exact)) {
    Write-Host "So với $([IO.Path]::GetFileNameWithoutExtension($baseline.Dump))"
    python $check $baseline.Dump $opt.Dump $Vocab $baseline.Ids $opt.Ids $MaxKL
    if ($LASTEXITCODE -ne 0) { $failed = $true }
  }
  if ($SweepStages) {
    Write-Host 'Stage 0 so với từng token'
    python $check $exact.Dump $base.Dump $Vocab $exact.Ids $base.Ids $MaxKL
    if ($LASTEXITCODE -ne 0) { $failed = $true }
    for ($stage = 1; $stage -lt $DenseStage; $stage++) {
      $run = Invoke-PrefillCheck "stage$stage" @{ LLMK_GPU_DENSE_STAGE = "$stage" }
      if ($run.Width -ne $Vocab) { throw 'Vocab không khớp' }
      python $check $exact.Dump $run.Dump $Vocab $exact.Ids $run.Ids $MaxKL
      if ($LASTEXITCODE -ne 0) { $failed = $true }
    }
  }
} finally {
  Get-ChildItem Env:LLMK_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
  foreach ($item in $saved) { Set-Item "Env:$($item.Name)" $item.Value }
  if (!$KeepDir) {
    foreach ($file in @('exact.bin','base.bin','opt.bin','repeat.bin')) {
      Remove-Item -LiteralPath (Join-Path $tmp $file) -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue
  }
}
if ($failed) { exit 1 }
exit 0
