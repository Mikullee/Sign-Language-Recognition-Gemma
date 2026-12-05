# SecureKnee42 安全評估報告

| 項目 | 內容 |
|---|---|
| 評估對象 | Knee42 手語辨識服務（`webservice/server.py`、`recognition/transformer/` 之模型載入與影片追蹤、`webservice/static/` 測試頁） |
| 基準版本 | 分支 `fix/web-auto-trigger-live-tuning`，commit `39b1a11`（2026-09-15） |
| 修正分支 | `security/secureknee42` |
| 評估日期 | 2026-12-04 |
| 評估範圍外 | 部署環境（Cloudflare Pages、tunnel、校內主機）與其他組員之前端、虛擬人程式 |
| 測試環境 | Windows 11、Python 3.12.14（conda 環境 `knee42`）、Node.js；服務僅以 `--http --host 127.0.0.1` 於本機啟動 |

## 1. 摘要

本次評估 9 個項目，發現 11 個問題，11 個均已修正，其中 2 個屬部分緩解（見第 5 節）。依本報告的分級，無「高」風險問題，「中」風險 4 個、「低」風險 7 個。

每個修正各為一個 commit（`SK-01` 至 `SK-10`），且各附對應測試。新增測試共 41 項，其中 38 項對應修正、3 項為回歸測試。逐一以修正前的程式碼驗證後，38 項中有 28 項在修正前失敗、修正後通過；其餘 10 項檢查的是原本就正確的行為（例如副檔名檢查、兩個 session 互不干擾），用來確認修正沒有破壞既有功能。原有測試 426 項於修正後全部通過，全套測試由 426 項增為 467 項；前端 Node.js 測試 24 項亦全數通過。

## 2. 方法

1. **原始碼審查**：逐行閱讀 `server.py`（769 行）及其呼叫的影片追蹤與模型載入程式。
2. **本機黑箱探測**：以腳本對本機服務（127.0.0.1）送出 60 餘個請求，涵蓋上傳、網址、job、stream、異常輸入、過大請求、路徑穿越與標頭。修正前後各執行一次並比對結果。
3. **模型完整性實測**：複製模型目錄後，以 5 種方式竄改副本（另加 1 組未竄改的對照組）並嘗試載入；原始模型檔未被更動。
4. **回歸測試**：每個問題撰寫自動化測試；`analyze_url` 開啟時的情境以 mock 取代 `yt-dlp` 與 DNS 查詢，不連線至任何外部網站。
5. **瀏覽器驗證**：以本機瀏覽器載入修正後的測試頁，確認 CSP 不會阻擋頁面腳本與 MediaPipe WASM。

### 風險分級

| 等級 | 定義 |
|---|---|
| 高 | 可直接造成未經授權的資料存取或遠端執行程式碼 |
| 中 | 可造成服務中斷、資源耗盡，或影響其他使用者的辨識結果 |
| 低 | 資訊洩漏、需特定條件或使用者自行操作才能觸發 |
| 資訊 | 未構成問題，但值得記錄的觀察 |

## 3. 評估結果總表

| # | 評估項目 | 結果 | 問題 | 風險 | 修正 |
|---|---|---|---|---|---|
| 1 | `analyze_upload`：副檔名、MIME、大小、時長、暫存檔 | 發現問題 | P1 暫存檔未清除 | 中 | SK-01 |
| | | | P2 未檢查 MIME 與檔案內容 | 低 | SK-01 |
| | | | P3 錯誤訊息洩漏伺服器路徑 | 低 | SK-02 |
| | | | P4 180 秒上限於追蹤完成後才套用 | 中 | SK-03 |
| | | | P5 檔名未跳脫即寫入頁面 | 低 | SK-04 |
| 2 | `analyze_url`：預設關閉、SSRF、命令注入 | 發現問題 | P6 開啟後可指向內部位址 | 中 | SK-05（部分緩解） |
| 3 | job id 可猜測性 | 通過 | — | 資訊 | 補回歸測試 |
| 4 | 模型完整性檢查 | 通過，有限制 | P7 竄改者同時改寫清單時無法偵測 | 低 | SK-10（選用，部分緩解） |
| 5 | stream session 隔離 | 發現問題 | P8 未帶 session 的請求共用同一狀態 | 中 | SK-07 |
| 6 | 異常輸入 | 發現問題 | P9 7 種輸入回傳 500 與例外訊息 | 低 | SK-06 |
| 7 | 過大請求 | 部分通過 | P10 停滯連線永不逾時 | 低 | SK-08 |
| 8 | 敏感路徑 | 通過 | — | 資訊 | 補回歸測試 |
| 9 | 安全標頭：CORS、CSP | 發現問題 | P11 缺少安全標頭、可跨站送出請求 | 低 | SK-09 |

## 4. 各項評估細節

### 項目 1：`/analyze_upload`

**預期結果**：只接受影片；單檔超過 200 MB 拒絕；影片超過 180 秒不予完整處理；任何情況下暫存檔都會被刪除。

**實際結果（修正前）**

| 測試 | 結果 |
|---|---|
| 副檔名 `.exe` | 400，暫存檔已刪除 ✔ |
| `Content-Length` 為 200 MB + 1 | 400，未讀取內容即拒絕 ✔ |
| multipart 無 boundary／無檔案欄位 | 400，但各留下 1 個暫存檔 ✘ |
| 送出 5 MB 後以 RST 中斷連線（宣告 50 MB） | 已收到的約 5 MB 留在暫存目錄，3 次測試皆如此 ✘ |
| 純文字檔命名為 `fake.mp4`、宣告 `text/plain` | 200，已排入佇列，交由 OpenCV 開啟時才失敗 ✘ |
| 上述失敗工作的錯誤訊息 | `cannot open video: <使用者暫存目錄>\tmpXXXXXXXX`（實際為含 Windows 帳號名稱的完整路徑），洩漏伺服器暫存路徑與帳號名稱 ✘ |
| 檔名 `<img src=x onerror=alert(1)>.mp4` | 原樣存為 job title，測試頁以 `innerHTML` 顯示 ✘ |
| 長影片 | `run_video()` 先追蹤整支影片，`analyze_video()` 之後才截掉 180 秒以後的影格 ✘ |

- **P1 暫存檔未清除（中）**：`_handle_upload` 以 `mkstemp()` 建立暫存檔後，若 multipart 解析拋出例外，程式在刪除檔案前就離開。格式錯誤的請求會留下空檔；上傳途中斷線時，已收到的內容整份留在 `%TEMP%`。重複送出中斷的上傳（每次最多 200 MB），可以逐步填滿磁碟。
- **P2 未檢查 MIME 與內容（低）**：只比對檔名副檔名，未檢查 part 的 `Content-Type`，也未檢查檔案開頭的容器簽章，任意內容都會交給 OpenCV／FFmpeg 解碼。
- **P3 錯誤訊息洩漏路徑（低）**：工作失敗時，原始例外字串直接回傳給前端。
- **P4 時長上限過晚套用（中）**：服務只有一個追蹤 worker。一支 200 MB 以內的長影片會被完整追蹤，期間其他使用者的上傳都在排隊。實測一支 400 秒的影片（5 fps，共 2,000 幀）：修正前追蹤全部 2,000 幀，耗時 58.1 秒，之後才截掉 180 秒以後的部分；修正後追蹤 901 幀即停止，耗時 34.1 秒，最終保留的影格同為 901 幀。
- **P5 檔名寫入 `innerHTML`（低）**：頁面以 `innerHTML` 顯示 job title、伺服器錯誤訊息與例外訊息。因 job id 不可猜測，實際上只會影響上傳者自己（self-XSS）。

**修正**

- SK-01：所有拒絕路徑都以 `try/finally` 刪除暫存檔；檔案 part 的 `Content-Type` 必須為 `video/*` 或 `application/octet-stream`；檔案開頭必須符合副檔名對應的容器簽章（MP4/MOV 的 `ftyp` 等 atom、WebM/MKV 的 EBML、AVI 的 `RIFF…AVI `）。
- SK-02：非預期的例外只回傳「the video could not be processed」，詳細內容寫入伺服器日誌。
- SK-03：`run_video(max_seconds=…)` 達到 180 秒即停止讀取影格，保留的影格與修正前完全相同。
- SK-04：測試頁新增 `esc()`，job title、伺服器訊息與例外訊息皆先跳脫再寫入。

**修正後實測**：上述各列皆被拒絕或正確處理，暫存目錄無殘留檔案。以專案內一支真實手語影片（`你好.mp4`）上傳，仍可通過內容檢查並完成辨識。

**改善建議**：單一 worker 仍是可用性瓶頸，建議限制佇列長度或每個來源的併發上傳數。

### 項目 2：`/analyze_url`

**預期結果**：預設關閉時拒絕；開啟後只能抓取公開網址，且網址不能變成 `yt-dlp` 的參數或 shell 指令。

**實際結果（修正前）**

- 預設關閉時回傳 400「URL fetching is disabled」✔。部署端的 proxy 也只轉送 `/predict`、`/stream`、`/health`、`/labels`，不轉送此路由。
- **命令注入：未發現**。`subprocess.run` 以參數陣列呼叫且未使用 shell；網址須以 `http://` 或 `https://` 開頭，不可能被解讀為 `yt-dlp` 的選項。含 `;`、`$(id)`、`--exec=` 的網址經測試確認只會成為單一參數。
- **P6 SSRF（中，僅在以 `--allow-url-fetch` 啟動時成立）**：只檢查網址開頭，`http://127.0.0.1`、`http://10.x`、`http://169.254.169.254`（雲端 metadata）等內部位址皆會被接受並交給 `yt-dlp` 下載。此外，請求本文沒有大小上限，未限制下載檔案大小，下載用的暫存目錄在工作結束後也不會刪除。

**修正（SK-05）**：新增 `validate_fetch_url()`，先解析主機名稱，所有解析結果都必須是公開位址（`ipaddress.is_global`）；`yt-dlp` 加上 `--ignore-config`、`--max-filesize 200 MB`，並在網址前加 `--`；請求本文上限 64 KB；工作結束後刪除下載目錄；下載失敗時不再回傳含路徑的例外字串。

**殘餘風險（部分緩解）**：檢查只在下載前進行一次，`yt-dlp` 跟隨的 HTTP 轉址與 DNS rebinding 不在檢查範圍內。

**改善建議**：維持預設關閉；若需開放，應在網路層（防火牆或 egress proxy）阻擋對內部網段的連線。

### 項目 3：job id

**預期結果**：無法以猜測的 job id 取得他人的分析結果。

**實際結果**：job id 為 `uuid.uuid4().hex`（122 位元隨機值）；不存在列出所有 job 的路由（`/jobs` 回傳 404）；猜測值 `0`、`1`、全零、`..%2f`、`%00` 一律回傳相同的 404。以 2⁻¹²² 的機率猜中，實務上不可行。

**風險**：資訊。持有 job id 即可讀取結果，屬於「持有即授權」設計；結果保留 1 小時後刪除。

**處理**：無需修正，已補回歸測試（`tests/test_sk42_regressions.py`）。

### 項目 4：模型完整性

**預期結果**：模型檔被改動時，`integrity_manifest.sha256` 檢查能偵測並拒絕載入。

**實際結果**：複製模型目錄後，以 5 種方式竄改副本，另以未竄改的副本作為對照組：

| 竄改方式 | 結果 |
|---|---|
| 未竄改（對照組） | 載入成功 |
| `best_model.pt` 翻轉 1 個位元 | 拒絕：SHA-256 不符 ✔ |
| 修改 `display_text_map.json` 的一個詞 | 拒絕：SHA-256 不符 ✔ |
| 刪除 `integrity_manifest.sha256` | 拒絕：清單不存在 ✔ |
| 從清單移除 `best_model.pt` 那一行 | 拒絕：缺少必要檔案 ✔ |
| 竄改權重，**並同步改寫清單中的雜湊** | **載入成功** ✘ |

合計 5 種竄改擋下 4 種。

以竄改過的副本啟動服務時，服務在載入階段拋出 `IntegrityError` 並拒絕啟動 ✔。另外，`torch.load(..., weights_only=True)` 可防止透過 pickle 執行任意程式碼 ✔。

- **P7（低）**：清單與模型放在同一目錄，能改寫模型檔的人也能改寫清單。因此這項檢查能防範損毀與部分竄改，但無法防範能完整控制該目錄的竄改者。

**修正（SK-10，部分緩解）**：新增選用參數 `--expected-manifest-sha256`（或環境變數 `SLR_EXPECTED_MANIFEST_SHA256`），由模型目錄以外的地方釘選清單本身的雜湊；不符時拒絕啟動。**預設未啟用**，必須在部署時指定才有效果。

**改善建議**：發布流程中將清單雜湊寫入啟動設定，或改用數位簽章驗證清單。

### 項目 5：stream session 隔離

**預期結果**：不同瀏覽器分頁的自動切段狀態互不影響。

**實際結果（修正前）**

- 兩個不同 session id 的狀態彼此獨立 ✔（session A 送出時間 50 秒的影格後，session B 送出 1 秒的影格未被丟棄）。
- **P8（中）**：請求未帶 `session` 時，伺服器一律使用 `"default"`。實測兩個未帶 session 的客戶端，第二個的影格因時間戳早於第一個而被丟棄（`discarded_frames=1`），校準狀態也會互相污染。
- session 數量沒有上限；測試頁以 `Math.random()` 產生 session id，不具密碼學強度。

**修正（SK-07）**：`session` 為必填，格式限 1–64 個英數字、`-`、`_`；同時存在的 session 上限 256 個，超過時回傳 503，既有 session 不受影響；測試頁改用 `crypto.getRandomValues` 產生 128 位元的 session id。

**改善建議**：團隊前端（`knee42-client.js`，不在本次範圍內）的 session id 同樣以 `Math.random()` 產生，其格式符合新規則，因此不受影響；仍建議比照改用 `crypto.getRandomValues`。

### 項目 6：異常輸入

**預期結果**：格式錯誤的請求回傳 4xx，不回傳 500，也不洩漏內部訊息。

**實際結果（修正前）**：11 種異常輸入中有 7 種回傳 500，並附上 Python 例外訊息：

| 輸入 | 修正前 | 修正後 |
|---|---|---|
| `/predict` 本文為 `[]` | 500 `'list' object has no attribute 'get'` | 400 |
| `/predict` 本文為 `"str"` | 500 | 400 |
| `/predict` 的 `timestamp` 為 `null` | 500 `float() argument must be …` | 200（視為未提供，以 30 fps 推算） |
| `/predict` 巢狀 10 萬層的 JSON | 500 `maximum recursion depth exceeded …` | 400 |
| `/stream` 本文為 `[]` | 500 | 400 |
| `/stream` 的 `frames` 為 `5` | 500 `'int' object is not iterable` | 400 |
| `/stream` 的 `timestamp` 為 `{}` | 500 | 400 |
| 非 JSON、非 UTF-8、`timestamp` 為 `"abc"`、`Content-Length: abc` | 400 ✔ | 400 |

未發現回傳完整 stack trace 的情況。

- **P9（低）**：回傳 500 且洩漏例外訊息。

**修正（SK-06）**：新增 `load_json_object()`，本文必須是 JSON 物件，過深的巢狀結構轉為 400；`frames` 必須是陣列，`timestamp` 必須是數字；非預期的例外只回傳「internal server error」，traceback 寫入伺服器日誌。

### 項目 7：過大請求

**預期結果**：超過上限的請求在讀取本文前就被拒絕；連線不能無限期占用資源。

**實際結果（修正前）**

- `/predict`、`/stream` 超過 64 MB、上傳超過 200 MB：皆在讀取本文前回傳 400 ✔（修正後改為較精確的 413）。
- 單一標頭行 70 KB：由標準函式庫回傳 431 ✔。
- **P10（低）**：送出標頭與 1 個位元組後停止傳送，20 秒後連線仍保持開啟。伺服器未設定逾時，且每條連線各占一個執行緒，大量停滯連線會耗盡資源（slowloris）。

**修正（SK-08）**：`Handler.timeout = 60`，連線連續 60 秒沒有資料即中斷。以修正後的服務實測，停滯連線在 60.0 秒時被關閉。上傳過程中只要持續有資料傳入，就不受此逾時影響。

### 項目 8：敏感路徑

**預期結果**：`.py`、`.md`、`.log`、私鑰等檔案無法透過 HTTP 讀取。

**實際結果**：測試 20 個路徑，包括 `../`、`..\`、`%2e%2e`、`/vendor/mediapipe/../../server.py`、`C:/Windows/win.ini`、`/../certs/server.key`、`/../../CLAUDE.md` 等，全部回傳 400 或 404 ✔。`_safe()` 以 `resolve()` 取得實際路徑後，確認其位於允許的目錄之內；URL 中的 `%2e` 不會被解碼，因此無法繞過。`static/` 目錄只有 `.html` 與 `.mjs` 檔。

**觀察（資訊）**：`/index.html::$DATA`（NTFS 替代資料流語法）會回傳 `index.html` 本身，沒有暴露額外內容。

**處理**：無需修正，已補回歸測試。

### 項目 9：安全標頭（CORS、CSP）

**預期結果**：CORS 不對外開放；HTML 有合理的 CSP；回應帶有基本的安全標頭。

**實際結果（修正前）**

- CORS：伺服器不送 `Access-Control-Allow-Origin`，不支援 `OPTIONS` preflight（501），所以其他網站讀不到回應 ✔。部署時的跨網域需求由團隊 proxy 處理，與本服務無關。
- **P11（低）**：
  - 無 `Content-Security-Policy`、`X-Content-Type-Options`、`X-Frame-Options`、`Referrer-Policy`。
  - `Server` 標頭揭露 `Python/3.12.14`。
  - 其他網站可用 `Content-Type: text/plain` 或表單送出 POST（不需 preflight）。實測帶外部 `Origin` 的 `/predict` 回傳 200，代表請求已被處理；配合上傳路由，可被用來從其他網站消耗服務資源。

**修正（SK-09）**

- HTML 回應加上 CSP：`default-src 'self'`；`script-src` 只允許同源檔案與頁面內嵌腳本的 SHA-256 雜湊（不使用 `'unsafe-inline'`），另加 MediaPipe 需要的 `'wasm-unsafe-eval'`；`object-src 'none'`、`base-uri 'none'`、`frame-ancestors 'none'`。
- 所有回應加上 `X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Referrer-Policy: no-referrer`；JSON 回應加上 `Cache-Control: no-store`；`Server` 標頭不再揭露 Python 版本。
- POST 的 `Origin` 若為其他網站，回傳 403；沒有 `Origin` 的請求（curl、團隊的伺服器端 proxy）不受影響。

**驗證過程中發現的問題**：第一版 CSP 直接以檔案原始位元組計算雜湊。Windows checkout 的 `index.html` 使用 CRLF 換行，但瀏覽器計算雜湊前會先把換行統一為 LF，結果真實瀏覽器擋下了所有內嵌腳本。單元測試因採用相同的錯誤算法而沒有發現，是在瀏覽器實測時才發現。修正後改為以 LF 換行計算雜湊，並補上與換行格式無關的測試。最終在瀏覽器中確認：頁面無 CSP 違規、`/health` 正常載入、詞彙表正常顯示、MediaPipe WASM 正常啟動。

## 5. 統計

| 統計項目 | 數量 |
|---|---|
| 評估項目 | 9 |
| 通過（無問題） | 2（項目 3、8） |
| 發現問題 | 11（中 4、低 7、高 0） |
| 已修正 | 11（其中 P6、P7 為部分緩解） |
| 修正 commit | 10（SK-01 至 SK-10），另有 1 個補充測試 commit、1 個報告 commit |
| 新增測試 | 41 |
| 全套測試 | 修正前 426 項通過；修正後 467 項全部通過 |

**評估 9 項、發現 11 個問題、修正 11 個**，其中 2 個為部分緩解：

- P6：HTTP 轉址與 DNS rebinding 仍不在檢查範圍內，此功能預設關閉。
- P7：清單釘選為選用功能，需在部署時啟用才有效果。

### 修正前後驗證方式

每個 commit 都做兩項檢查：

1. 在該 commit 執行全套測試，必須全部通過。10 個修正 commit 皆通過，測試數依序為 428、434、435、437、439、446、451、454、461、463 項。
2. 將該 commit 的測試套用到前一個 commit（尚未修正）的程式碼上執行，確認測試確實能偵測到問題。

| 修正 | 修正前失敗／該修正的測試數 | 修正前即通過的測試（原本就正確的行為） |
|---|---|---|
| SK-06 | 2／2 | — |
| SK-01 | 4／7 | 錯誤副檔名、超過大小上限、合法容器格式 |
| SK-02 | 1／1 | — |
| SK-03 | 2／2 | — |
| SK-04 | 2／2 | — |
| SK-05 | 5／7 | 預設關閉、下載目錄清除（已由 SK-02 提供） |
| SK-07 | 4／5 | 兩個 session 互不干擾 |
| SK-08 | 1／3 | 超過大小上限（已由 SK-06 提供）；停滯連線測試本身指定了逾時，用來驗證機制 |
| SK-09 | 5／7 | 不對外開放 CORS、同源與無 Origin 的請求仍可使用 |
| SK-10 | 2／2 | — |
| 合計 | 28／38 | |

## 6. Commit 對照

| 編號 | Commit | 問題 | 測試檔 |
|---|---|---|---|
| SK-01 | `a07f0f6`、`120e595` | P1、P2 | `tests/test_sk42_upload.py` |
| SK-02 | `384732c` | P3 | `tests/test_sk42_job_errors.py` |
| SK-03 | `d88727a` | P4 | `tests/test_sk42_video_duration.py` |
| SK-04 | `1c78b02` | P5 | `tests/test_sk42_page_escaping.py` |
| SK-05 | `c231794` | P6 | `tests/test_sk42_url_fetch.py` |
| SK-06 | `1496b8b` | P9 | `tests/test_sk42_malformed_input.py` |
| SK-07 | `d3cfe7d` | P8 | `tests/test_sk42_stream_sessions.py` |
| SK-08 | `e8b92a6` | P10 | `tests/test_sk42_slow_requests.py` |
| SK-09 | `79a24be` | P11 | `tests/test_sk42_headers.py` |
| SK-10 | `2c79c67` | P7 | `tests/test_sk42_model_integrity.py` |
| — | 本報告所在 commit | 項目 3、8 回歸測試 | `tests/test_sk42_regressions.py` |

共用測試工具：`tests/secureknee42_harness.py`（在 127.0.0.1 的隨機埠啟動真實的 HTTP 服務）。SK-06 最先提交，因為其他修正都會用到它新增的錯誤處理。

## 7. 重現方式

```powershell
conda activate knee42
python -m pytest tests -p no:cacheprovider
node --test tests/web_*.test.*
python -m webservice.server --http --host 127.0.0.1 --port 8642
```

所有測試僅在本機執行，不需要網路連線。
