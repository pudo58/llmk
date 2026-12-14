# Prompt kiểm tra D0

Mẫu đối chứng gốc `ids_400.txt` có 94 ID phân biệt. Hai prompt dài lặp nguyên mẫu 5 và 10 lần. Tạo lại trong một thư mục mới bằng PowerShell 7 rồi so SHA-256 với [D0](../../../docs/D0_D1.md).

```powershell
$src = Get-Content -Raw ref/fixtures/d0/ids_400.txt
$dst = New-Item -ItemType Directory -Path "$env:TEMP/llmk-ids-$([guid]::NewGuid())"
foreach ($n in 1,5,10) {
    $file = Join-Path $dst "ids_$($n*400).txt"
    ((,$src * $n) -join ' ') | Set-Content -NoNewline -Encoding ascii $file
    Get-FileHash $file
}
```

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
