# 测试素材目录（原始素材只读保护）

请将你的深空摄影测试素材按天体分文件夹放入本目录，例如：

```text
datasets/samples/
  ngc7000/
    composite.tif        # 成品图（必需，支持 TIF/PNG/FITS）
    starless.tif         # 无星图（可选，有则更佳）
    stars.tif            # 恒星图（可选，有则更佳）
    metadata.fits        # 含 WCS 的 FITS（可选）
  m42/
    ...
```

> 说明：本目录已加入 `.gitignore`，不会提交到 Git；所有程序只会只读读取此目录，不修改原图。
