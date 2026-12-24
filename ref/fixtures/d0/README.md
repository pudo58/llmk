# Prompt kiểm tra D0

Mẫu đối chứng gốc `ids_400.txt` có 94 ID phân biệt. Hai prompt dài lặp nguyên mẫu 5 và 10 lần. Tạo lại trong một thư mục mới bằng PowerShell 7 rồi so SHA-256 với bảng bên dưới.

```powershell
$src = Get-Content -Raw ref/fixtures/d0/ids_400.txt
$dst = New-Item -ItemType Directory -Path "$env:TEMP/llmk-ids-$([guid]::NewGuid())"
foreach ($n in 1,5,10) {
    $file = Join-Path $dst "ids_$($n*400).txt"
    ((,$src * $n) -join ' ') | Set-Content -NoNewline -Encoding ascii $file
    Get-FileHash $file
}
```

| Tệp | SHA-256 |
|---|---|
| `ids_400.txt` | `9a5605897f39cb1806aeb30924cf7f57bb57bcf9a7e9534c634be37ee0bf1b50` |
| `ids_2000.txt` | `7af4824e2cf597ca7df047bb5dcb64e47b9f73ebfefbb55a0c7e544d543e4a39` |
| `ids_4000.txt` | `3b6a693f90fa1df16c075a15e41faab6566024a5f911d82eac4be1defd0493ea` |

Ba mẫu dưới đây dùng từ điển và merges trong GGUF Qwen4-35B-A3B-Q4_K_M, BPE ByteLevel với add_prefix_space=False, không thêm BOS/EOS hay chat template. Đã kiểm tra giải mã lại đúng văn bản. Mẫu dialog kết thúc bằng một dấu cách.

## vi.txt

```text
Sau trận mưa đêm, con đường đến trường vẫn ngập ở hai đoạn. Lan xuất phát từ nhà lúc bảy giờ, mang theo một cuốn sổ, chiếc ô màu xanh và bản đồ các tuyến xe buýt. Tại ngã ba, cô gặp một bác tài đang đổi lộ trình vì cây đổ. Nếu em là Lan, em sẽ nhắn gì cho cô giáo và chọn phương án nào để đến trường an toàn? Giải thích bằng tiếng Việt.
```

## code.txt

```text
Review this Python function. Find a failing input, trace it by hand and give a corrected implementation with two tests.
def merge_ranges(items):
    result = []
    for start, stop in sorted(items):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], stop)
        else:
            result.append((start, stop))
    return result

A failing case is
```

## dialog.txt

```text
Minh: Thứ bảy mình có bốn giờ ở Huế trước chuyến tàu về Đà Nẵng. Bà đi cùng mình và không thể leo nhiều bậc thang.
An: Bạn gửi hành lý ở đâu, và muốn ăn món gì?
Minh: Mình gửi ở ga, muốn thử bánh khoái. Nếu trời mưa thì nên thay đổi lịch thế nào?
An:
```
