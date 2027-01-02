# Irodori-TTS の Speech Dispatcher 連携

Speech Dispatcher のカスタム出力モジュールから Irodori-TTS v5 を使うための常駐デーモンと軽量クライアントです。

## 構成

- `server.py`: モデルをメモリ（GPU/CPU）に常駐させ、Unix ドメインソケットで合成要求を受けるデーモン。Speech Dispatcher のデフォルト `Timeout 5` で出力モジュールが終了してもモデルを再ロードしません。
- `client.py`: 標準ライブラリのみの軽量クライアント（PyTorch を import しないため高速起動）。`sd_irodori.py` から呼ばれて WAV を標準出力へ流します。
- `sd_irodori.py`: Speech Dispatcher のカスタム出力モジュール。発話テキスト全体をモジュールプロトコルで受け取り、シェルコマンドの引数長制限を受けずに `client.py --stdin` へ渡します。WAV は設定した `PlayCommand`（既定 `play -q -`）へストリームし、停止・一時停止・再開を処理します。
- `app.py`: GTK4 の Speech Dispatcher リーダー。出力モジュール・言語・音声・速度・声の高さ・音量・句読点・スペリング・SSML を操作でき、一時停止・再開・現在の発話の停止・キュー全取消とサーバーの発話イベント表示に対応します。終了時に設定を保存し、次回起動時に復元します。
- `config.py`: 設定読み込み・バリデーション・話速/音量マッピング。
- `irodori.conf`: `sd_irodori.py` 用の設定テンプレート。
- `config.example.json`: サーバー設定とボイスプロファイルの例。
- `irodori-tts-spd.service`: `systemd --user` 用ユニットファイル。
- `speechd_config.py`: `~/.config/speech-dispatcher/speechd.conf` 内の `irodori` 用 `AddModule` / `DefaultModule` / `LanguageDefaultModule` を管理する標準ライブラリのみのヘルパー。
- `install.sh`: `~/.local/libexec/speech-dispatcher-modules/` に `sd_irodori` ランチャーを、`~/.config/speech-dispatcher/modules/` に `irodori.conf` を、`~/.config/irodori-tts-spd/` に設定を配置し、`~/.config/speech-dispatcher/speechd.conf` への `AddModule` 追加・削除も行うスクリプト（`--uninstall` / `--purge` で削除も可能）。
- `tune_voices.py`: 参照音声の候補生成・音響スコア選定（F0・抑揚・帯域エネルギー・周期性）・スペクトログラム出力を行う調整スクリプト。候補と検証音声は音響評価の前に `KG.versatile_audio_super_resolution` の AudioSR で 48 kHz へ超解像度化します。`--list-presets` で利用可能なプリセットを一覧表示できます。
- `voice_evaluation.py`: `tune_voices.py` と GTK4 リーダーの音源評価で共有する音響指標・スコア・アーティファクト/こもり診断・AudioSR 復元・AADD 診断の処理。重い依存は評価実行時に遅延読み込みします。

## セットアップ

### 1. 設定ファイルを配置

```bash
chmod +x speech_dispatcher/install.sh
./speech_dispatcher/install.sh
```

`systemd --user` で自動起動したい場合は `--systemd` を付けて実行します。

```bash
./speech_dispatcher/install.sh --systemd
```

利用する Python を指定したい場合は `PYTHON_BIN=/path/to/python ./speech_dispatcher/install.sh` を使ってください（存在しない場合はエラーになり、シェルから解決できる絶対パスが設定に書き込まれます）。`XDG_CONFIG_HOME` を変更している場合も、systemd ユニットにはその配置先の `config.json` が書き込まれます。

既存の `voices/*.wav` は既定では上書きされません。`tune_voices.py --apply` などで更新した参照音声を配置先へ反映したい場合は `./speech_dispatcher/install.sh --update-voices` を実行してください（`config.json` は既存のまま保持されます）。`config.json` と参照 WAV を同梱の標準設定へ戻したい場合は `./speech_dispatcher/install.sh --reset` を実行します（`--systemd` と併用するとユニットも再生成されます）。

導入したモジュール（`sd_irodori` / `irodori.conf`）、`speechd.conf` の `irodori` エントリ、および systemd ユニットを削除する場合は `--uninstall` を実行します。`config.json`・参照 WAV・リーダーの保存設定は既定で保持され、`--purge` を併用すると `~/.config/irodori-tts-spd/` ごと削除します。

```bash
./speech_dispatcher/install.sh --uninstall
./speech_dispatcher/install.sh --uninstall --purge
```

### 2. `~/.config/speech-dispatcher/speechd.conf` を編集

`install.sh` が `~/.config/speech-dispatcher/speechd.conf`（未作成なら `/etc/speech-dispatcher/speechd.conf` からコピー）に `AddModule` 行を自動で追加・更新します。標準モジュールとして使いたい場合は、リーダー UI の「標準モジュールにする」ボタン（または `speechd.conf` への追記）で設定できます。

```text
AddModule "irodori" "/home/yourname/.local/libexec/speech-dispatcher-modules/sd_irodori" "/home/yourname/.config/speech-dispatcher/modules/irodori.conf"
LanguageDefaultModule "ja" "irodori"
# 全体を Irodori-TTS にしたい場合:
# DefaultModule irodori
```

※Speech Dispatcher 0.12.1 では実行ファイル名を相対名 `"sd_irodori"` にすると、`~/.local/libexec/speech-dispatcher-modules/sd_irodori` を確認した後に `/usr/lib/speech-dispatcher-modules/sd_irodori` を実行しようとして失敗するため、必ず絶対パスを指定してください。

### 3. デーモンを起動

```bash
python3 speech_dispatcher/server.py --config ~/.config/irodori-tts-spd/config.json
```

起動時にソケットパスの既存ファイルが Unix ソケットでない場合は削除せずエラーにします。別のデーモンが同じソケットで待ち受けている場合も起動を拒否し、古いソケットが残っている場合だけ削除して作り直します。設定ファイル・ローカルチェックポイント・ボイスの参照 WAV が存在しない場合も、モデルを読み込む前にエラーにします。

設定と実行ファイルの整合性だけを確認したい場合は `--check-config` を付けると、モデルを読み込まずに検証して終了します。

```bash
python3 speech_dispatcher/server.py --config ~/.config/irodori-tts-spd/config.json --check-config
```

`server.py` の主要な設定項目は `config.json` のほかにコマンドラインでも上書きできます（`--codec-repo`、`--cfg-guidance-mode`、`--cfg-scale-text` / `--cfg-scale-speaker` / `--cfg-scale-voice` / `--cfg-scale-style`、`--pin-memory`、`--rf-cuda-graph` / `--no-rf-cuda-graph`、`--mf-cuda-graph` / `--no-mf-cuda-graph`、`--trim-tail` / `--no-trim-tail`、`--warmup-text` など。`--help` に全一覧があります）。

疎通確認:

```bash
python3 speech_dispatcher/client.py --ping
python3 speech_dispatcher/client.py --list-voices
python3 speech_dispatcher/client.py --info   # デバイス・精度・ボイス設定などを JSON 表示
```

`client.py` はデーモンのソケットがまだ存在しない場合、`irodori-tts-spd.service` が起動中または稼働中なら、モデルの読み込みが終わってソケットができるまで最大 `--timeout` 秒（既定 120 秒）待ちます。待ち時間は `--connect-wait SECONDS` または環境変数 `IRODORI_SPD_CONNECT_WAIT`（`0` で待たない）で上書きできます。デーモンが停止しているときは待たずにエラーにします。

`systemd --user` を使う場合:

```bash
systemctl --user daemon-reload
systemctl --user enable --now irodori-tts-spd.service
```

### 4. Speech Dispatcher を再起動してテスト

```bash
killall speech-dispatcher    # 既存の Speech Dispatcher を終了（未起動なら無視してOK）
spd-say -O                   # モジュール一覧に irodori が表示されることを確認
spd-say -o irodori "こんにちは。Speech DispatcherからIrodori-TTSを使っています。"
```

Speech Dispatcher の再起動が必要なのは、初回セットアップ時と `sd_irodori.py` / `irodori.conf` / `speechd.conf` を変更・再インストールしたときだけです。`irodori-tts-spd.service` を後から起動・再起動しても Speech Dispatcher の再起動は不要です。`sd_irodori.py` はクライアントや再生コマンドが失敗しても終了せず、`702 END` を返して待機に戻り、`client.py` は起動中のデーモンを待つため、デーモン起動前の発話でモジュールが落ちず、起動後の次の発話からそのまま再生できます。一時停止時は再生プロセス群を止め、再開時は続きから再生し、停止時はプロセス群を終了します。

別のボイスや話速・音量も指定できます:

```bash
spd-say -o irodori -L                       # 合成ボイス名の一覧を表示
spd-say -o irodori -t female2 "こちらは落ち着いた女性の声です。"
spd-say -o irodori -t male2 "こちらは重厚な低音の男性の声です。"
spd-say -o irodori -y whisper_female "ささやき声で話します。"
spd-say -o irodori -y news_male "ニュース読み風の男性の声です。"
spd-say -o irodori -r 40 "少し速めに話します。"
spd-say -o irodori -i -30 "少し小さめの音量で話します。"
```

### プリセット一覧

`-t`（`--voice-type`）には各タイプの最後に定義されたプリセットが割り当てられ、`-y`（`--synthesis-voice`）では全プリセットを名前で直接指定できます。

| プリセット名 | `-t` タイプ | 特徴 |
| --- | --- | --- |
| `default` | `female1` | 透明感のある明るい標準ヒロイン系 |
| `calm_female` | `female2` | 優しく包み込む穏やかなお姉さん系 |
| `bright_female` | `female3` | 弾けるように明るく快活な女性 |
| `news_female` | `female1` | 知的で華やかなアナウンサー・生徒会長系 |
| `cool_female` | `female2` | 低めで凛としたクールビューティー系 |
| `soft_female` | `female2` | 柔らかく儚げな甘めトーン（`<soft>`） |
| `whisper_female` | `female2` | 甘い息遣いのささやき声（`<whisper>`） |
| `calm_male` | `male1` | 優しく頼もしい低中音の青年系 |
| `deep_male` | `male2` | 渋く貫禄のある低音ボイス |
| `bright_male` | `male3` | 爽やかで勢いのある若手主人公系 |
| `news_male` | `male1` | 知的で精悍な執事・指揮官系 |
| `elder_male` | `male2` | 渋みと気品のある師匠・老紳士系 |
| `little_boy` | `child_male` | 幼く元気で無邪気な小さな男の子 |
| `calm_boy` | `child_male` | おとなしく優しい美少年系 |
| `cool_boy` | `child_male` | クールで少し大人びた年上少年系 |
| `boy` | `child_male` | 明るく元気な少年系 |
| `little_girl` | `child_female` | 幼くて可愛い小さな女の子 |
| `calm_girl` | `child_female` | おっとり優しい透明感のある少女 |
| `energetic_girl` | `child_female` | 元気いっぱいで活発な少女 |
| `girl` | `child_female` | 透明感たっぷりの可愛い少女・妹系 |

※既に `~/.config/irodori-tts-spd/config.json` がある状態でプリセットを更新する場合、`install.sh` は既存 `config.json` と既存 `voices/*.wav` を上書きしないため、`./speech_dispatcher/install.sh --reset` を実行してからデーモンと Speech Dispatcher を再起動してください（手動で `config.example.json` と `voices/*.wav` をコピーしても同じです）。

```bash
./speech_dispatcher/install.sh --systemd --reset
```

## 長文の分割合成

長いテキストは次の順で分割し、文ごとに Irodori-TTS で合成してから元の順に連結します。

1. 改行で段落に分けます。
2. 段落を文に分けます。句点は日本語の `。` / `？` / `！`、および空白の直後またはテキスト末尾にある ASCII の `.` / `?` / `!` です。
3. 1文がモデルのトークン上限または1回の生成の音声長上限を超える場合は、その文の中央に最も近い `、` で2分割します。`、` がなければ中央に最も近い空白で分割し、それでも分割できない場合はタグを壊さずに分割できないためエラーにします。分割後の片方がまだ上限を超える場合は同じ規則を繰り返します。
4. `[笑い]` などの `[...]` タグや `<whisper>...</whisper>` などのスコープ付きタグの内側では分割しません。

`sd_irodori.py` は Speech Dispatcher の出力モジュールプロトコルで `SPEAK` のテキスト全体を受け取り、`client.py` の標準入力へ渡します。`sd_generic` の `$DATA` をシェルコマンドへ埋め込む方式と違い、Linux の 1 引数あたり約 128 KiB の上限を超える長文（日本語で約 4 万 3 千文字以上）もそのままデーモンへ渡せます。モジュール自身はテキストを分割せず、デーモン側の段落・文単位の分割と無音挿入に任せます。既存環境では `install.sh` を再実行してモジュール設定を更新し、`speechd.conf` の `AddModule` を `sd_irodori` / `irodori.conf` に変更して Speech Dispatcher を再起動してください。

分割した各チャンクには同じボイスプロファイル（`voice_caption` / `ref_wav`、`style_caption`、`text_prefix` / `text_suffix`）と同じ話速（`rate` から計算した `duration_scale`）を適用し、乱数シードも全チャンクで共通にします（`seed` 未指定ならリクエスト開始時に1つ選んで再利用します）。音声は元の順に並べ、同じ段落内の文間には `0.3` 秒、段落間には `0.7` 秒の無音を挿入します。

`client.py` は標準出力へ書き出すとき（`sd_irodori.py` からの通常の再生経路）、デーモンへ `stream: true` を付けて要求します。デーモンは登録済みボイスでは文ごとの長さ推定と合成を遅延実行し、最初のチャンクが合成でき次第、サイズ未確定の RIFF/WAVE ヘッダに続けて PCM を逐次送ります。`client.py` は受け取ったチャンクをそのまま `sd_irodori.py` の再生パイプ（`irodori.conf` の `PlayCommand`、既定 `play -q -`）へフラッシュするため、全文の合成完了を待たずに最初の文から再生が始まり、次の文は前の文の再生中に並行して合成・追加されます。デーモンは再生側への送信を待つスレッドとは別のワーカースレッドで次の文を先読み合成するため、再生がバックプレッシャーで詰まっても後続チャンクの処理は進み、分割間の待ちは設定された無音時間（文間 0.3 秒・段落間 0.7 秒）だけになります。再生速度に合わせて送信がブロックされるストリーム中は、要求読み取り用の 30 秒タイムアウトを送信に適用しません（長いチャンクでも `timed out` にならず、切断時は送信エラーで終了します）。`--output` でファイルへ保存する場合や、ストリーム未対応のデーモンへ接続した場合は従来どおり完成した1つの WAV を返します。

分割が必要なリクエストは登録済みのボイス名（`config.json` の `voices` のキー）を指定する必要があります。`voice` が `none`・未指定・未登録の名前で、かつ文や長さによる分割が発生する場合は `invalid_argument` エラーを返します。分割が不要な単文では従来どおり `default`（なければ先頭のボイス）へフォールバックします。

長文を多数のチャンクに分けて連続合成すると、チャンクごとに長さが違うため PyTorch の CUDA キャッシュが断片化し、VRAM 不足になることがあります。`server.py` は起動時に `PYTORCH_CUDA_ALLOC_CONF` が未設定なら `expandable_segments:True` を設定し（既存の値を上書きしません）、文ごとの長さ推定とチャンク合成の後に未使用の CUDA キャッシュを解放します。それでも VRAM が足りない場合は、`config.json` で `low_vram: true` にするか、`--low-vram` や `--no-rf-cuda-graph`（MeanFlow では `--no-mf-cuda-graph`）を付けて起動してください。

## GTK4 リーダー（`app.py`）

`python3-speechd` と GTK4 が入っている環境で起動します。

```bash
# 既定の Speech Dispatcher に接続（モジュールや音声は最初に選ぶ）
python3 speech_dispatcher/app.py

# Irodori-TTS モジュールとプリセット音声を最初から指定
python3 speech_dispatcher/app.py --module irodori --language ja --voice calm_female
python3 speech_dispatcher/app.py --rate 25 --pitch 0 --volume 80 --text "こんにちは。"
```

`--address` で `unix:/path/to/speechd.sock` や `inet:host:port` を指定でき、`--no-autospawn` で自動起動を止められます。編集する Irodori-TTS サーバー設定ファイルは `--server-config PATH` で指定できます（既定は `IRODORI_SPD_CONFIG`、なければ `~/.config/irodori-tts-spd/config.json`）。`--punctuation {none,some,most,all}`、`--spelling` / `--no-spelling`、`--ssml` / `--no-ssml` で初期状態を指定できます。画面では出力モジュール・言語・音声と、速度・声の高さ・音量（`-100..100`）を変更でき、「読み上げる文章」の右側のドロップダウンから `speech_dispatcher/examples/*.txt` の例文を選んで読み込めます。「詳細設定」に句読点の読み上げ・スペリング・SSML モードがあります。初回接続時は指定しなかった速度・声の高さ・音量・句読点を Speech Dispatcher の現在値から読み取り、「既定音声」を選ぶと `SYNTHESIS_VOICE none` でモジュール既定の声へ戻します。音声一覧は選んだ言語で絞り込まれ、再接続時は直前のモジュール・言語・音声とスライダー/句読点の選択を引き継ぎます。`Ctrl+Enter` で読み上げ、`Ctrl+R` で再接続、`Escape` で全停止します。接続が切れた場合はステータスにエラーを表示し、読み上げ操作を無効化します（`Ctrl+R` または「再接続・再取得」で復帰）。

終了時の設定（モジュール・言語・音声・速度・高さ・音量・句読点・スペリング・SSML）は `~/.config/irodori-tts-spd/reader-state.json` に保存され、次回起動時に読み込まれます。CLI で明示した値は保存値より優先され、保存値がない項目だけ Speech Dispatcher の現在値を使います。保存先は `--state-file PATH` で変更でき、`--no-state` で読み書きを無効にできます。環境変数 `IRODORI_SPD_READER_STATE` でも保存先を指定できます。保存ファイルが壊れている場合はエラーを表示しつつ、Speech Dispatcher の現在値で起動します。接続・再接続の通信はバックグラウンドで行い、完了後に画面へ反映するため、Speech Dispatcher の起動待ちでウインドウが固まりません。

右側パネル上部の「セットアップ」では、「インストール」（`install.sh --systemd`）、「標準設定へ戻す」（`install.sh --systemd --reset`）、「アンインストール」（`install.sh --uninstall`）を実行できます。起動後にバックグラウンドでインストール状態を判定し、最新版が入っていればボタンを「インストール済」にして無効化し、更新が必要なら「アップデート」に変え、未インストールなら「アンインストール」を無効化します。インストール・更新・アンインストール後にも再判定します。いずれもバックグラウンドで実行し、完了後に `systemctl --user daemon-reload` でユニットを再読み込みしてサービス状態を更新します。「標準設定へ戻す」は `config.json` と参照 WAV を同梱の標準設定に戻しますが、リーダーの保存設定（`reader-state.json`）は保持します。

タイトル右端のアイコンボタンで右側パネルを非表示・再表示できます。右側パネルの「Irodori-TTS サーバー設定（音源含む）」では、`config.json` の基本設定と音源プロファイルを読み込んで編集し、保存できます。基本設定ではチェックポイント種別とパス、コーデック、推論デバイス・精度、サンプリング/ガイダンス設定、CUDA Graph やウォームアップなどを変更できます。「音源プロファイル」は折りたため、音源の追加・削除と、`ref_wav` / `voice_caption` / `style_caption` / `text_prefix` / `text_suffix` / `duration_scale` / `seed` の編集ができます。`warmup_text` と `text_prefix` では、同梱の `tags.csv`（`docs/tags.csv` の全タグに日本語訳を付けたもの）を使ってタグを補完できます。`[` の内側で英語タグまたは日本語訳を入力すると入力欄の下に候補が表示されます。候補は Tier 1 → Tier 2 → Tier 3 の順に並び、Tier 1 は太字、Tier 2 は標準、Tier 3 は斜体で表示されます。`↑` / `↓` で選択、`Enter` / `Tab` で確定、`Escape` で候補を閉じます。`<` に続けて `<whisper>` などのスコープタグを入力すると、対応する閉じタグも補完されます。編集中のフォームから「参照音源を評価」と「style captionなど適用後を評価」を個別に実行できます。参照音源の評価は設定中の `ref_wav` を AudioSR で復元してから、適用後の評価は現在の音源・`style_caption`・`text_prefix` / `text_suffix`・サーバー基本設定で短い文章を合成してから、それぞれ音響指標・総合スコア（音源名がプリセットと一致する場合）・アーティファクト/こもり・AudioSR 前後の AADD 診断を表示します。評価はバックグラウンドで実行され、復元 WAV は `~/.cache/irodori-tts-spd/voice-evaluations/`（`XDG_CACHE_HOME` があればその配下）に保存されるので試聴できます。保存時は `config.py` の厳密な検証を通し、不正なキー・型・値や `ref_wav` と `voice_caption` の併用はエラーとして表示してファイルを書き換えません。「保存してサーバー再起動」を押すと、保存成功後に Irodori-TTS デーモン（`irodori-tts-spd.service`）を再起動し、結果を設定欄に表示します。保存した内容は次回の Irodori-TTS デーモン再起動時に反映されます。

その下の「サービス管理」では、`speech-dispatcher.service` と `irodori-tts-spd.service` の状態（稼働中・停止・失敗・未インストールなど）を確認し、開始・停止・再起動できます。Irodori-TTS デーモンには「自動起動を有効化」「自動起動を無効化」ボタンもあり、`systemctl --user enable/disable irodori-tts-spd.service` を実行します。操作は `systemctl --user` で行い、Speech Dispatcher の停止時はソケット経由の自動再起動を防ぐため `speech-dispatcher.socket` も停止します。Speech Dispatcher を開始・再起動した後は、起動完了を待ってアプリがバックグラウンドで自動再接続します（サービス経由の再接続ではクライアントライブラリの自動起動を使わず、起動直後の接続失敗も数秒間再試行します）。`irodori-tts-spd.service` は `install.sh --systemd` で配置したユニットが対象で、未配置の場合は「未インストール」と表示されます。systemd のユーザーインスタンスに接続できない環境では状態取得エラーを表示します。サービス管理の下にある「GNOME スクリーンリーダー」では、GNOME 設定のアクセシビリティ→視覚→スクリーンリーダーと同じ `gsettings` キー（`org.gnome.desktop.a11y.applications screen-reader-enabled`）を切り替えられます。スクリーンリーダーを有効にすると「スクリーンリーダーの設定を開く」ボタンが有効になり、GNOME 設定の「設定」ボタン相当として Orca の設定画面（`orca --setup`）を開きます。さらに下の「Firefox」では、「Firefox でテストページを開く」ボタンから `speech_dispatcher/firefox-tts-test.html` を Firefox で開けます。

各サービスの「ログを表示」を押すと、`journalctl --user --unit <unit> --lines 200 --no-pager --output=short-iso --reverse` で取得した直近 200 行のログを新しい順に表示します。ログは「ログ更新」で再取得でき、「閉じる」または「ログを隠す」で折りたためます。サービス操作後、ログ欄を開いている場合は自動でログを再取得します。`journalctl` がない環境やユーザージャーナルを読めない環境では、ログ欄にエラーを表示します。サービス管理とログはメインウインドウ右側の専用パネルに表示し、メイン画面にはスクロールバーを付けません。右パネルだけが必要に応じて縦スクロールするため、ログを開いても画面の高さを超えず、ログを開いたときは右パネルがログ欄の位置まで自動でスクロールします。

## パラメータ対応

| Speech Dispatcher | 範囲（既定値） | Irodori-TTS での挙動 |
| --- | --- | --- |
| `rate` | `-100..+100` (`0`) | `duration_scale = base * 2^(-rate/100)`（`0.85..3.0` にクランプ。速すぎる値は文末が切れるため下限を設けています） |
| `volume` | `-100..+100` (`+100`) | 線形ゲイン `(volume + 100) / 200` を PCM_16 出力へ適用（`-100` は無音） |
| `pitch` | `-100..+100` (`0`) | 互換のため受理しますが、Irodori-TTS では未使用です |
| `language` | 言語コード | 受理しますが、声の設定は `voices` プロファイルで決まります |
| `voice` | `AddVoice` で対応付け | `config.json` の `voices` プロファイルを選択（未知の名前は `default`、なければ先頭へフォールバック。ただし長文分割時は登録済みの名前が必要） |

`client.py` は数値オプション（`--rate` / `--volume` / `--pitch` / `--timeout`）の非数値や `NaN` / 無限大をエラーにします。`server.py` は JSON リクエストの型・有限値を検証し、不正な値にはエラー応答を返します。

## カスタマイズ（`~/.config/irodori-tts-spd/config.json`）

`config.py` は未知のキー、型違い、非有限値、不正な `t_schedule_mode` / `cfg_guidance_mode`、負の `cfg_scale_*` を読み込み時に拒否します。

- `checkpoint` または `hf_checkpoint`: ローカルチェックポイントか Hugging Face のリポジトリ ID のどちらか一方を指定します（既定は `hf_checkpoint`）。
- `codec_repo`: 使用する DACVAE コーデックのリポジトリ ID。
- `model_device` / `codec_device`: 推論デバイス。未指定なら利用可能なデバイスを使います。
- `model_precision` / `codec_precision`: 未指定（`null`）なら CUDA 環境では `"fp16"`、それ以外では `"fp32"`。
- `low_vram` / `pin_memory`: VRAM 節約や pinned memory の設定。
- `voices.<name>.ref_wav`: 参照音声で声を固定します（`voice_caption` とは併用不可）。相対パスは `config.json` のディレクトリ基準です。
- `voices.<name>.voice_caption`: 声質を文章で指定します。`seed` を固定すると毎回近い声が出やすくなります（完全に同一の話者を固定したい場合は `ref_wav` を推奨）。
- `voices.<name>.style_caption`: 全体の話し方・雰囲気を指定します。
- `voices.<name>.text_prefix` / `text_suffix`: 入力が `[` や `<` で始まっていない場合のみ先頭・末尾に付与するタグ（例: `text_prefix: "<whisper>[gentle, breathy]"`, `text_suffix: "</whisper>"`）。
- `duration_scale`: 声ごとの基本話速倍率（正の有限値）。
- `t_schedule_mode`: `"nonuniform"`（既定・24ステップで高速）、`"linear"`（40ステップ）、`"sway"`。
- `num_steps`: RF サンプリングのステップ数（未指定ならモード既定値、正の整数）。
- `cfg_guidance_mode`: `"independent"` または `"alternating"`。
- `cfg_scale_text` / `cfg_scale_speaker` / `cfg_scale_voice` / `cfg_scale_style`: ガイダンス強度（有限かつ 0 以上）。
- `rf_cuda_graph` / `mf_cuda_graph` / `trim_tail`: 推論の高速化・後処理設定。
- `warmup` / `warmup_text`: 起動時のウォームアップ合成。

ソケットパスを変更したい場合は環境変数 `IRODORI_SPD_SOCKET`、設定ファイルパスを変更したい場合は `IRODORI_SPD_CONFIG`、GTK4 リーダーの保存設定パスを変更したい場合は `IRODORI_SPD_READER_STATE` を指定してください。

## 声の調整・再選定（`tune_voices.py`）

`librosa` / `matplotlib` / `numpy` / `soundfile` が入っている環境で、プリセットの音響チェックや候補の再探索ができます（GPU VRAM が必要なため、必要に応じて `server.py` を一時停止して実行してください）。

生成した音声は、48 kHz へリサンプルした後にローパスフィルタをかけ、`speech_dispatcher/KG.versatile_audio_super_resolution/` に配置した AudioSR で超解像度化してから音響指標の測定・スコアリング・検証を行い、保存する参照 WAV と検証 WAV も 48 kHz の超解像度化後の音声になります。AudioSR はローパスフィルタで帯域を落とした音声で学習されており、学習時と異なる高域の切れ方（コーデック由来の欠落など）では高域をうまく補完できないことがあるため、AudioSR へ渡す前にクリーンなローパスフィルタを適用してカットオフを揃えます。既定のカットオフは 12 kHz で、`--audiosr-lowpass-hz`（0 より大きく 24000 未満）で変更できます。また AudioSR の生成帯域は 10〜28 dB ほど過剰で、高い帯域の耳に刺さる歪みや休止部のヒスになりやすいことがあるため、超解像度化の直後に同梱の学習済み出力キャリブレーション（`calibration_v3.pt`、音源の包絡から帯域別・フレーム別のゲインを予測し、生成帯域だけを抑える）を適用することもできます。音声の魅力が変わりやすいため、既定では `--audiosr-calibration off` で無効にしています。`bundled` を指定すると同梱のキャリブレーションを適用し、学習済みキャリブレーションファイルのパスを渡すこともできます。スコアリングでは従来のピッチ・スペクトル指標に加えて、ポップ音やクリック音（高域の孤立した過渡音）、ノイズ的なバズ・量子化（スペクトル平坦度）、金属音のような固定周波数の共鳴（高域の集中度と時間的な安定度）を検出して減点し、機械的な候補を選ばれにくくします。また、安価なマイクのようなこもった音を避けるため、有声音区間における明瞭度帯域（2.5〜8 kHz）と低中域（100〜600 Hz）の比が極端に低い候補（高域の急な減衰や低中域の膨らみ）や、フレームごとの中央値で高域（3.5〜8 kHz）が存在感の帯域（1.5〜3.5 kHz）に対して極端に乏しい候補（1.5〜3.5 kHz に偏った鼻声・箱鳴り感）を検出し、こもり・鼻声と判定された候補（`muf > 0`）はスコアに関係なく即座に棄却し、棄却対象が残らず有効な候補がない場合はエラーで停止します。検証音声でこもり・鼻声（`muf > 0`）が出た場合は棄却せず、大きく目立つ警告を表示して検証結果と `summary.json` の `verify_warning` に記録します。測定値と減点はログの `click` / `sf` / `art` / `clarity` / `hfp` / `muf` とスペクトログラムにも表示されます。AADD による劣化検出は AudioSR の前後両方で行い、どちらかで劣化を検出した候補は棄却します。AudioSR の初回実行時は Hugging Face からモデル（`speech` は約 6.18 GB）を取得します。既定では `--audiosr-model speech`、`--audiosr-device auto`、`--audiosr-steps 50`、`--audiosr-sampler ddim` を使用し、`--audiosr-model`（`basic` / `speech`）、`--audiosr-device`、`--audiosr-steps`（1〜1000）、`--audiosr-sampler`（`ddim` / `dpmpp2m` / `ddpm`）、`--audiosr-guidance-scale`、`--audiosr-seed` で変更できます。Irodori-TTS と AudioSR を同じ GPU に常駐させて VRAM 不足にならないよう、Irodori-TTS の合成中は AudioSR の重みを CPU へ退避し、合成後は Irodori-TTS 側をオフロードしてから AudioSR を実行します。単体のモデルでも VRAM に収まらない場合は `--audiosr-device` で別 GPU や CPU を指定してください。Irodori-TTS の出力が 24 kHz の場合は、評価前に AudioSR が 48 kHz へリサンプルします。

```bash
# 利用可能なプリセット名と説明を表示（モデル不要）
python3 speech_dispatcher/tune_voices.py --list-presets

# 現在のプリセットを別文章で検証してスペクトログラムを保存
python3 speech_dispatcher/tune_voices.py --audit-only --output-dir outputs/voice_audit

# 指定したプリセットだけ 6 候補ずつ再探索し、最良候補を検証
python3 speech_dispatcher/tune_voices.py \
  --voices calm_male deep_male whisper_female \
  --candidates 6 --output-dir outputs/voice_tune

# 選定結果をそのまま speech_dispatcher/voices/ へ反映
python3 speech_dispatcher/tune_voices.py --voices deep_male --candidates 8 --apply
```

`--audit-only` と `--apply` は同時に指定できません。`--list-presets` は `--audit-only` / `--apply` / `--voices` と併用できません。存在しないボイス名や空の `--verify-text` はモデルを読み込む前にエラーになります。`--voices` を省略した候補探索では `config.json` のボイスのうち定義済みプリセットに一致するものだけを対象にし、カスタムボイスが混ざっていてもエラーになりません（`--audit-only` では設定済みボイスをすべて対象にします）。候補探索と検証には `config.json` の `cfg_guidance_mode`、`cfg_scale_*`、`t_schedule_mode`、`num_steps`、`rf_cuda_graph` / `mf_cuda_graph`、`trim_tail` が反映され、`--cfg-scale-text` / `--cfg-scale-speaker` / `--cfg-scale-voice` / `--cfg-scale-style` で上書きできます。`--apply` は WAV を `speech_dispatcher/voices/` にコピーするだけで、`config.json` は更新しません。

## 注意事項

- 発話が中断された場合（`spd-say -C` やスクリーンリーダーの停止）、再生パイプは `sd_irodori.py` がプロセスグループごと停止し、合成待ちキュー内で既に切断されたリクエストはスキップされます。
- 初回起動時（`warmup: true`）に Triton カーネルや CUDA Graph のコンパイルが走るため数秒〜十数秒かかりますが、2 回目以降の合成は高速です。
