# AI 協作過程紀錄

## 步驟一：環境準備與計畫擬定
- **目標**：實作 4x12 Cliff Walking 環境，並比較 Q-learning 與 SARSA 兩種演算法的表現。
- **決策**：
  - 根據需求設定 $\epsilon = 0.1$, $\alpha = 0.1$, $\gamma = 0.9$，訓練回合為 500 次。
  - 為了讓收斂曲線更平滑（如同 Sutton ＆ Barto 書中圖示），在實作 `cliff_walking.py` 時加入了多個 Run（50 次）來取平均值，並透過 moving average 稍微平滑化收斂曲線。

## 步驟二：程式實作與執行
- **目前進度**：已建立 `cliff_walking.py`。
- **預期結果**：執行腳本後，會產出 `cliff_walking_reward.png`。從理論上我們預期 Q-learning 雖然能學到最佳路線（緊貼懸崖），但在 $\epsilon$-greedy 策略下偶爾會掉入懸崖，導致平均 Reward 較低；SARSA 則是會選擇一條遠離懸崖的較安全路線，獲得較高且穩定的平均 Reward。
- **測試結果**：已成功安裝 `numpy` 與 `matplotlib`，並順利執行腳本產出 `cliff_walking_reward.png`。圖表結果如預期：SARSA 在平均獎勵上高於 Q-learning，因為它學會了較安全的遠離懸崖路線；而 Q-learning 嘗試沿著邊緣走，受到 $\epsilon$-greedy 探索的影響，經常掉下懸崖而產生大扣分。

## 步驟三：分析圖表與撰寫報告
- **目標**：根據實驗產出的圖表以及演算法的理論差異，撰寫完整的作業報告 `report.md`。
- **決策與執行**：
  - 分析了 Q-learning 選擇懸崖邊路徑但因 $\epsilon$-greedy 導致平均獎勵低的原因（因為它是 Off-policy，只看最佳動作不顧探索風險）。
  - 分析了 SARSA 選擇安全遠路以規避隨機探索風險的原因（因為它是 On-policy，將探索的潛在扣分也納入期望值中）。
  - 探討了兩者在穩定性上的差異與現實應用的選擇情境。
  - 已將所有分析結構化輸出至 `report.md`，完成作業的核心論述要求。

## 步驟三補充：視覺化最終策略 (Policy)
- **目標**：從訓練完成的 Q-table 中提取出 Q-learning 與 SARSA 的最終策略，並使用 `matplotlib` 將網格地圖及方向箭頭畫出來。
- **決策與執行**：
  - 修改了 `cliff_walking.py`，加入 `draw_policy()` 函數。
  - 成功提取每個狀態具有最大 Q-value 的動作，轉換成 ↑, ↓, ←, →，並標示出 S(起點)、G(終點)、C(懸崖)。
  - 輸出為 `cliff_policy.jpg`，圖中可清楚看見 Q-learning 的箭頭緊貼著懸崖邊緣，而 SARSA 的箭頭則引導往上繞遠路，完美呼應前面的理論分析。

## 步驟四：總結與版控
- **目標**：完成專案所有開發與測試，並透過 Git 進行版本控制與推送。
- **決策與執行**：
  - 我們成功實作了完整的強化學習環境與兩種演算法，並產出了對比圖表與視覺化網格圖。
  - 完成了具備理論深度的作業報告 `report.md`。
  - 接下來將初始化 Git 儲存庫，將所有 Python 程式碼、Markdown 報告、以及輸出的圖表（png 與 jpg）進行 commit，等待使用者提供 Remote URL 進行最後的 push。
  - 此為 AI 協作過程紀錄的最後一步。
