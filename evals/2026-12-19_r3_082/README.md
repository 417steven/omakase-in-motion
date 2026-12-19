# 用定案材料 r3_082 重跑所有策略和訓練 — 2026-12-17～19

材料：`fits/2026-12-16_fit_joint29` 的 **r3_082**（2026-12-16 定為最終材料；握壽司外形 1438 顆小球，硬接觸 `contact_tc = 0.0005`，步長 3.223e-05 s）。

## 計分規則

這種材料壓多少就凹多少，用舊的「殘留凹痕 > 3 mm 算夾散」規則時，所有策略都是 0%。所以這次**只有壽司散成兩塊以上才算夾散**，凹痕另外當品質指標回報。

- 策略測試：環境照舊用 3 mm 規則跑（teacher 的停止點和這個門檻有關），跑完再用 `scripts/balls_rescore.py --set none` 重新計分。
- 示範資料、D/F/E 的評估、強化學習：環境直接用 `--crush-set 1000`（等於不看凹痕）。

## 結果（三種輸送帶速度 0.05 / 0.10 / 0.15 m/s，每種 10 回合）

### 規則策略（每組設定 30 回合）

| 策略 | 設定 | 成功 | 平均凹痕 |
|---|---|---|---|
| **Oracle** | F 0.8 N、v 10 mm/s | **30/30** | 4.70 mm |
| Oracle | F 1.2 N、v 10 mm/s | 30/30 | 6.95 mm |
| Oracle | F 0.8 N、v 5 mm/s | 23/30 | 4.87 mm |
| Oracle | F 1.2 N、v 5 mm/s | 20/30 | 6.99 mm |
| Oracle | F 0.5 N、v 10 / 5 mm/s | 15/30、11/30 | 3.88、3.77 mm |
| Oracle | F 0.3 N、v 10 / 5 mm/s | 3/30、3/30 | 2.96、2.74 mm |
| **C 定力** | F 1.0 N、v 10 mm/s | **28/30** | 6.50 mm |
| C 定力 | F 2.0 N、v 10 mm/s | 28/30 | 11.25 mm |
| C 定力 | F 0.5 N、v 10 mm/s | 13/30 | 3.69 mm |
| C 定力 | F 1.0 N、v 3 mm/s | 12/30 | 5.16 mm |
| C 定力 | F 2.0 N、v 3 mm/s | 10/30 | 7.63 mm |
| C 定力 | 其餘 v 1 / 3 mm/s 和 F 0.3 N | 0–2/30 | — |
| C 低夾力 | F 0.1 / 0.15 / 0.2 N × v 1 / 3 / 10 mm/s | 0/270 | 0.8–2.0 mm |
| A | w 20 / 21 mm、hard | 8、4、7/30 | 4.26、3.37、4.40 mm |
| A | w 22–24 mm | 0/30 | — |
| B | w 20 / 21 mm、hard | 5、2、6/30 | 3.13、2.74、3.25 mm |
| B | w 22–24 mm | 0/30 | — |
| teacher | — | 0/30 | 2.96 mm |

### 學習方法（每格 10 回合；三者用同一組隨機種子）

| | 0.05 m/s | 0.10 m/s | 0.15 m/s | 合計 | 凹痕中位數 |
|---|---|---|---|---|---|
| D（Diffusion Policy，影像＋狀態） | 1 | 1 | 2 | 4/30 | 4.7 mm |
| F（Diffusion Policy） | 1 | 2 | 0 | 3/30 | 4.7 mm |
| E（D ＋ PPO 殘差，10 輪） | 1 | 6 | 2 | **9/30** | 5.0 mm |

- E 和 D 的差距還不顯著（Fisher exact，9/30 對 4/30，p ≈ 0.21；只看 0.10 m/s 的 6/10 對 1/10，p ≈ 0.06）。
- 強化學習訓練時每輪 16 回合，成功數依序是 2、3、0、0、1、1、1、0、1、2（`policies/E_rl_log.csv`），看不出有在進步。
- D、F、E 一共 90 回合，失敗的 74 回合裡有 70 回合是夾起來後在放下前掉落。它們的最大夾力平均約 0.8–0.9 N，跟 Oracle 0.8 N 差不多，所以比較像是搬運途中夾得不穩。這一點還沒看影片確認。

### 看到的規律

- **夾爪要合得快**：C 定力在 10 mm/s 最好，1 mm/s 幾乎全部「沒夾到」或「推走」（夾爪還沒合起來，壽司已經被輸送帶帶走）。
- **太輕會掉、太重凹痕大**：0.5 N 以下大多掉落或沒夾到；2.0 N 成功 28/30，但凹痕 11 mm，這個規則下仍算成功。
- Oracle 0.8 N、10 mm/s 是成功率和凹痕兼顧得最好的設定。

## 2026-12-19 改用「放在盤子內就算成功」

D 的 trace（`eval_policy_fragile.py --trace`，seed 50000、50001，0.10 m/s）發現兩件事：

- **策略的放開判定太晚**：評估程式要等夾爪指令比最大值低 10 個單位才算放開，這時開口已經多張了約 4–6 mm。r3_082 壓下去不會彈回來，軟墊早就碰不到壽司，所以會被判成「放開前就掉了」。其實張開的前一刻兩片軟墊都還有力（0.33／0.74 N、0.27／0.70 N）。手寫規則是在開始張開時就判定，沒有這個問題，所以只有 D／F／E 吃虧。
- **壽司在搬運途中往下滑**：D 的夾爪指令一直很穩（約 71–73），開口甚至收窄約 2 mm，但壽司在兩指之間往下滑了 8–11 mm，夾力從約 0.6–0.9 N 降到 0.2–0.7 N。

所以 Steven 決定改用新的成功規則：**壽司最後放在盤子內（離盤子中心 5 cm 內、貼近盤面），沒有散開、也沒有卡在夾爪上，就算成功**，不管中途怎麼放下去的。用原本的資料重新計分就好（`scripts/balls_rescore.py --set none --plate`），不用重跑。每組設定的結果在 `success_on_plate.csv`。

| 方法 | 設定 | 成功（新規則） | 舊規則（只算散開） |
|---|---|---|---|
| Oracle | F 0.8 N、v 10 mm/s | **30/30** | 30/30 |
| Oracle | F 1.2 N、v 10 mm/s | 30/30 | 30/30 |
| C 定力 | F 1.0 N、v 10 mm/s | **30/30** | 28/30 |
| C 定力 | F 2.0 N、v 10 mm/s | 30/30 | 28/30 |
| C 定力 | F 0.5 N、v 10 mm/s | 19/30 | 13/30 |
| E | — | **26/30** | 9/30 |
| F | — | 23/30 | 3/30 |
| D | — | 21/30 | 4/30 |
| A | w 20 mm | 13/30 | 8/30 |
| B | w 20 mm | 8/30 | 5/30 |
| teacher | — | 2/30 | 0/30 |
| C 低夾力 | F 0.1–0.2 N | 2/270 | 0/270 |

D／F／E 各速度（每格 10 回合）：

| | 0.05 m/s | 0.10 m/s | 0.15 m/s |
|---|---|---|---|
| D | 6 | 6 | 9 |
| F | 6 | 9 | 8 |
| E | 8 | 8 | 10 |

注意：從夾爪滑落、剛好掉在盤子上的也算成功；D／F／E 搬運時壽司下滑的問題，新規則看不出來。

## 怎麼跑的

- 策略測試（server7）：
  ```
  python scripts/eval_balls.py --group A B teacher oracle --n 10 --workers 24 \
    --mat results_balls/fit_joint29/press_fit.json --timestep 3.223454519070822e-05 --out results_balls/eval_r3_082_ABTO
  python scripts/eval_balls.py --group C --n 10 --workers 16 ... --out results_balls/eval_r3_082_C
  python scripts/eval_balls.py --group C --F 0.1 0.15 0.2 --n 10 --workers 8 ... --out results_balls/eval_r3_082_Clow
  python scripts/balls_rescore.py --set none results_balls/eval_r3_082_C results_balls/eval_r3_082_C_pieces
  ```
- 示範資料＋D/F 訓練＋E 強化學習＋評估（`scripts/run_oracle_DF.sh`）：
  ```
  TAG=r3_082 OUT=results_r3_082_DF MAT=results_balls/fit_joint29/press_fit.json \
  DT=3.223454519070822e-05 CRUSH_SET=1000 N_EVAL=10 EVAL_T=0.5 GPU=<free card> \
    nohup bash scripts/run_oracle_DF.sh > results_r3_082_DF.log 2>&1 &
  ```
  - 示範資料：Oracle（F 0.8 N、v 10 mm/s）400 回合，留下 400 筆（teacher 成功 99%）。
  - D、F 各訓練 60000 步（D 在第 25600 步左右因記憶體不足被砍，從 20000 步的存檔續訓）。
  - E：每輪 16 回合、8 個 worker，每輪約 2.7 小時。原本設 20 輪，2026-12-18 改成 10 輪（`outputs/r3_082_rl_iters`），第 10 輪存檔後停掉強化學習，再用第 10 輪的權重評估。
- 每回合約 30–60 分鐘（舊的 54 顆小球環境約 29 秒）。

## 檔案

- `strategies/{ABTO,C,Clow}_episodes.csv`：每回合結果（已經用「只算散開」重新計分）；`*_rescore.csv`：各種凹痕門檻下的成功率。
- `policies/{D,F,E}_v{0.05,0.1,0.15}_{episodes.csv,summary.json}`：D/F/E 的評估結果。
- `policies/E_rl_log.csv`：強化學習每輪紀錄（`wall_s` 是累計秒數）。
- `pipeline_log.txt`：`run_oracle_DF.sh` 的紀錄。

影片和模型在 GitHub Release `eval-r3-082-2026-12-19`。
