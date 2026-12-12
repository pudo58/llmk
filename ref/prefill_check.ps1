# Bước 6: kiểm prefill tối ưu (mặc định) so với prefill chính xác (LLMK_PREFILL_BATCH=1, từng token
# như decode) theo logits của các bước sinh: top-1 trùng, max |Δlogit|, KL, và chuỗi greedy.
param(
  [string]$Exe = '',
  [string]$Model = 'C:/Users/ADMIN/models/Qwen4-35B-A3B-Q4_K_M.gguf',
  [Parameter(Mandatory=$true)][string]$Ids,
  [string]$Ram = '24GiB',
  [int]$MaxNew = 8,
  [int]$Ctx = 4352,
  [int]$Vocab = 0
)
$ErrorActionPreference = 'Continue'
if ($Exe -eq '') { $Exe = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) '..\target\release\llmk.exe' }
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$tmp = [IO.Path]::GetTempPath()
function Run([string]$Tag, [hashtable]$Env) {
  Get-ChildItem env: | Where-Object Name -like 'LLMK_*' | ForEach-Object { Remove-Item "env:$($_.Name)" }
  foreach ($k in $Env.Keys) { Set-Item "env:$k" $Env[$k] }
  $dump = Join-Path $tmp "llmk_logits_$Tag.bin"
  if (Test-Path $dump) { Remove-Item $dump }
  $env:LLMK_LOGITS_DUMP = $dump
  $out = & $Exe bench --model $Model --ids-file $Ids --ctx $Ctx --max-new $MaxNew --ram $Ram --gpu --json 2>&1 | ForEach-Object { $_.ToString() }
  Get-ChildItem env: | Where-Object Name -like 'LLMK_*' | ForEach-Object { Remove-Item "env:$($_.Name)" }
  $ids = [regex]::Match(($out -join ' '), '"token_ids":\[([^\]]*)\]').Groups[1].Value
  $pf = ($out | Select-String 'prefill: ').Line
  [pscustomobject]@{ Dump = $dump; Ids = $ids; Prefill = $pf }
}
$exact = Run 'exact' @{ LLMK_PREFILL_BATCH = '1' }
$opt = Run 'opt' @{}
$v = $Vocab
if ($v -le 0) {
  $steps = ($exact.Ids -split ',').Count - ((Get-Content $Ids -Raw).Trim() -split '\s+').Count
  $v = [int]((Get-Item $exact.Dump).Length / 4 / [math]::Max(1, $steps))
}
"exact: $($exact.Prefill)"
"opt:   $($opt.Prefill)"
python (Join-Path $here 'prefill_check.py') $exact.Dump $opt.Dump $v $exact.Ids $opt.Ids
exit $LASTEXITCODE
