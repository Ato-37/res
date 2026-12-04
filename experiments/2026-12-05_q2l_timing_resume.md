# q2l速度156本：WSL再起動後の安全な再開

2026-12-05 Codex、05:16 JST。固定計画: experiments/2026-12-05_token_drop_accuracy_plan.md B。12/5 05:07:47 JSTにWSLが再起動し、元の一時systemdサービスが消失。GPUプロセスなし、RAM available約19GiB、disk空き757GiBを個別昇格で確認。原因は再起動そのものまで確認、再起動の起因は未特定。

元出力はmetadata＋95本の完全な行（元動画番号31–125）と切れた末尾1行。切れた行は解析へ入れず、元ファイルを保存。途中の時間・効果は集計せず、新規実験基準も変更しない。元shard SHAと原計画のsplit・selection・runtime metadataを照合するresume-onlyコードを追加。動画番号126から元のcohort index95–155の61本だけを、新規排他的shardに書く。条件順回転は元のiを使い、最初の動画だけのwarmupを重複しない。

対象コード: scripts/mtf_v2/flow_q2l_timing.py, q2l_timing_resume.py, test_q2l_timing_resume.py。CPU人工テスト7件とpy_compile通過、独立監査で元index・条件回転・末尾切断・重複/欠損拒否を確認。05:16 JST、GPU空を確認してmtf-q2l-resume-dec05.serviceで開始、MainPID4853。新規shardはq2l_timing_20261205_resume_shard01.jsonl、元shard保全。

見込み: 残61本×4条件=244計測forward、ロードを含め約10–15分。GPUは1ジョブ。完走後、両shardのmetadata/件数/失敗/有限値/no-op parity/全156覆盖を検証し、効果を読む。その後に固定済み注意量対照を始める。

05:20 JST: マージ監査器 `scripts/mtf_v2/q2l_timing_merge_audit.py` を結果閲覧前に追加。元shard SHA・resume marker・split/selection/runtime・元動画番号31–186の全件・no-op parity・時間の有限正値を検証してから、排他的な新規merged JSONLとprovenance sidecarを作る。CPU人工テスト8件通過。元95本と再開61本のスクリプトハッシュはGit commitから再構成したもので、実行時バイトを直接証明する元metadataはないと記録する。

05:22 JST: 監査器へ元計画のsplit SHA256 d8a689…と選抜順位SHA256 807be…を固定。任意の整合した別manifestを誤受理しない。人工テストは固定違反の拒否も含め8件通過。
