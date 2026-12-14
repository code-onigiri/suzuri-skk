#!/usr/bin/env python3
"""Build `dicts/emoji_v1.tsv` (Japanese hiragana & English shortcode -> Emojis & Kaomoji)
from Unicode CLDR Japanese/English annotations (Unicode-3.0) + curated Japanese Kaomoji.

Output format (UTF-8, strictly sorted by `key` for O(log N) Rust binary search):
    <key>\t<emoji1;name|emoji2;name|...>\t<kaomoji1|kaomoji2|...>

Attribution: Unicode CLDR Emoji Annotations (SPDX: Unicode-3.0).
"""

from __future__ import annotations

import gzip
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLDR_DIR = ROOT / "artifacts/dicts_raw/cldr"
JMDICT_PATH = ROOT / "artifacts/dicts_raw/JMdict_e.gz"
OUT_PATH = ROOT / "dicts/emoji_v1.tsv"

# Codepoints that render as monochrome text unless paired with U+FE0F (VS16)
NEEDS_VS16 = {
    0x2600, 0x2601, 0x2602, 0x2603, 0x260E, 0x2611, 0x261D, 0x2620, 0x2622, 0x2623,
    0x2626, 0x262A, 0x262E, 0x262F, 0x2638, 0x2639, 0x263A, 0x2660, 0x2663, 0x2665,
    0x2666, 0x2668, 0x267B, 0x267E, 0x2692, 0x2694, 0x2695, 0x2696, 0x2697, 0x2699,
    0x269B, 0x269C, 0x26A0, 0x26B0, 0x26B1, 0x26C8, 0x26CF, 0x26D1, 0x26D3, 0x26E9,
    0x26F0, 0x26F1, 0x26F4, 0x26F7, 0x26F8, 0x26F9, 0x2702, 0x2708, 0x2709, 0x270C,
    0x270D, 0x270F, 0x2712, 0x2714, 0x2716, 0x271D, 0x2721, 0x2733, 0x2734, 0x2744,
    0x2747, 0x2763, 0x2764, 0x27A1, 0x2934, 0x2935, 0x2B05, 0x2B06, 0x2B07, 0x3030,
    0x303D, 0x3297, 0x3299, 0x1F004, 0x1F170, 0x1F171, 0x1F17E, 0x1F17F, 0x1F202,
    0x1F237, 0x1F321, 0x1F324, 0x1F325, 0x1F326, 0x1F327, 0x1F328, 0x1F329, 0x1F32A,
    0x1F32B, 0x1F32C, 0x1F336, 0x1F37D, 0x1F396, 0x1F397, 0x1F399, 0x1F39A, 0x1F39B,
    0x1F39E, 0x1F39F, 0x1F3CB, 0x1F3CC, 0x1F3CD, 0x1F3CE, 0x1F3D4, 0x1F3D5, 0x1F3D6,
    0x1F3D7, 0x1F3D8, 0x1F3D9, 0x1F3DA, 0x1F3DB, 0x1F3DC, 0x1F3DD, 0x1F3DE, 0x1F3DF,
    0x1F3F3, 0x1F3F5, 0x1F3F7, 0x1F43F, 0x1F441, 0x1F4FD, 0x1F549, 0x1F54A, 0x1F56F,
    0x1F570, 0x1F573, 0x1F574, 0x1F575, 0x1F576, 0x1F577, 0x1F578, 0x1F579, 0x1F587,
    0x1F58A, 0x1F58B, 0x1F58C, 0x1F58D, 0x1F590, 0x1F5A5, 0x1F5A8, 0x1F5B1, 0x1F5B2,
    0x1F5BC, 0x1F5C2, 0x1F5C3, 0x1F5C4, 0x1F5D1, 0x1F5D2, 0x1F5D3, 0x1F5DC, 0x1F5DD,
    0x1F5DE, 0x1F5E1, 0x1F5E3, 0x1F5E8, 0x1F5EF, 0x1F5F3, 0x1F5FA, 0x1F6CB, 0x1F6CD,
    0x1F6CE, 0x1F6CF, 0x1F6E0, 0x1F6E1, 0x1F6E2, 0x1F6E3, 0x1F6E4, 0x1F6E5, 0x1F6E9,
    0x1F6F0, 0x1F6F3,
}

# Curated high-priority emoji rankings for everyday Japanese readings & shortcodes
CURATED_EMOJIS: dict[str, list[tuple[str, str]]] = {
    "えもじ": [
        ("😊", "笑顔"), ("😂", "嬉し泣き"), ("🥺", "ぴえん"), ("👍", "いいね"),
        ("🙏", "お願い"), ("❤️", "ハート"), ("✨", "キラキラ"), ("🔥", "炎"),
        ("🎉", "クラッカー"), ("😭", "号泣"), ("😅", "苦笑い"), ("🤔", "考え中"),
        ("👀", "注目"), ("🚀", "ロケット"), ("✅", "チェック"), ("💡", "ひらめき"),
    ],
    "えがお": [("😊", "笑顔"), ("😄", "にっこり"), ("😁", "満面の笑み"), ("☺️", "ほほえみ"), ("😆", "大笑い"), ("🥰", "うっとり")],
    "わら": [("😂", "嬉し泣き"), ("🤣", "爆笑"), ("😆", "大笑い"), ("😄", "笑顔"), ("😁", "ニカッ")],
    "わらい": [("😂", "嬉し泣き"), ("🤣", "爆笑"), ("😆", "大笑い"), ("😄", "笑顔")],
    "ばくしょう": [("🤣", "爆笑"), ("😂", "嬉し泣き"), ("😆", "大笑い")],
    "くさ": [("🤣", "爆笑"), ("😂", "嬉し泣き"), ("🌿", "草"), ("🌱", "双葉")],
    "なき": [("😭", "号泣"), ("😢", "泣き顔"), ("🥹", "うるうる"), ("🥺", "ぴえん"), ("😿", "泣く猫")],
    "なく": [("😭", "号泣"), ("😢", "泣き顔"), ("🥹", "うるうる"), ("🥺", "ぴえん")],
    "かなしい": [("😢", "悲しい"), ("😭", "号泣"), ("😞", "がっかり"), ("😔", "しょんぼり")],
    "ぴえん": [("🥺", "ぴえん"), ("🥹", "うるうる"), ("😭", "号泣"), ("😢", "泣き顔")],
    "いかり": [("😠", "怒り"), ("😡", "激怒"), ("💢", "怒りマーク"), ("😤", "ぷんすか"), ("🤬", "激おこ")],
    "おこ": [("😠", "怒り"), ("😡", "激怒"), ("💢", "怒りマーク"), ("😤", "ぷんすか")],
    "おこる": [("😠", "怒り"), ("😡", "激怒"), ("💢", "怒りマーク"), ("😤", "ぷんすか")],
    "はーと": [("❤️", "赤いハート"), ("🩷", "ピンクハート"), ("💕", "2つのハート"), ("💖", "キラキラハート"), ("🫶", "ハートの手"), ("💙", "青いハート"), ("💛", "黄色いハート"), ("🤍", "白いハート")],
    "あい": [("❤️", "愛"), ("🥰", "大好き"), ("😍", "ハート目"), ("🫶", "ハートの手"), ("💕", "ハート")],
    "すき": [("❤️", "好き"), ("🥰", "大好き"), ("😍", "ハート目"), ("🫶", "ハートの手"), ("💕", "ハート")],
    "ねこ": [("🐱", "猫"), ("🐈", "猫"), ("😺", "笑う猫"), ("😸", "ニヤリ猫"), ("🐾", "肉球"), ("🐈‍⬛", "黒猫")],
    "いぬ": [("🐶", "犬"), ("🐕", "犬"), ("🐾", "肉球"), ("🐕‍🦺", "盲導犬")],
    "ほし": [("⭐", "星"), ("✨", "キラキラ"), ("🌟", "輝く星"), ("💫", "流れ星"), ("🌠", "流星")],
    "きらきら": [("✨", "キラキラ"), ("🌟", "輝く星"), ("💫", "めまい星"), ("⭐", "星")],
    "ひ": [("🔥", "炎"), ("❤️‍🔥", "燃えるハート"), ("🕯️", "ろうそく")],
    "ほのお": [("🔥", "炎"), ("❤️‍🔥", "燃えるハート")],
    "みず": [("💧", "水滴"), ("💦", "汗"), ("🌊", "波"), ("🚰", "飲み水")],
    "あせ": [("😅", "苦笑い"), ("💦", "汗"), ("😰", "冷や汗"), ("😓", "焦り")],
    "おつ": [("🙇", "お辞儀"), ("👏", "拍手"), ("🍵", "お茶"), ("✨", "キラキラ"), ("☕", "コーヒー")],
    "おつかれ": [("🙇", "お辞儀"), ("👏", "拍手"), ("🍵", "お茶"), ("✨", "キラキラ"), ("☕", "コーヒー")],
    "ありがとう": [("🙏", "感謝"), ("🙇", "お辞儀"), ("✨", "キラキラ"), ("💕", "ハート"), ("☺️", "笑顔")],
    "かんしゃ": [("🙏", "感謝"), ("🙇", "お辞儀"), ("✨", "キラキラ")],
    "ごめん": [("🙇", "お辞儀"), ("🙏", "お願い"), ("💦", "汗"), ("😢", "泣き顔")],
    "どげざ": [("🙇", "土下座"), ("🙏", "お願い")],
    "おめでとう": [("🎉", "クラッカー"), ("🎊", "くす玉"), ("🥳", "お祝い顔"), ("🎂", "誕生日ケーキ"), ("👏", "拍手")],
    "いわい": [("🎉", "クラッカー"), ("🎊", "くす玉"), ("🥳", "お祝い"), ("🥂", "乾杯")],
    "おはよう": [("☀️", "太陽"), ("🌅", "日の出"), ("👋", "手を振る"), ("😊", "笑顔")],
    "こんにちは": [("👋", "手を振る"), ("😊", "笑顔"), ("☀️", "太陽")],
    "こんばんは": [("🌙", "三日月"), ("🌃", "夜景"), ("👋", "手を振る")],
    "おやすみ": [("😴", "睡眠"), ("🌙", "月"), ("💤", "ZZZ"), ("🛏️", "ベッド")],
    "ねむい": [("😴", "眠い"), ("🥱", "あくび"), ("💤", "ZZZ")],
    "いいね": [("👍", "いいね"), ("👏", "拍手"), ("✨", "キラキラ"), ("💯", "100点"), ("❤️", "ハート")],
    "ぐっど": [("👍", "グッド"), ("👌", "OK"), ("✨", "キラキラ")],
    "おっけー": [("👌", "OK"), ("🙆", "OKポーズ"), ("👍", "いいね"), ("✅", "チェック")],
    "りょうかい": [("🫡", "敬礼"), ("👌", "OK"), ("👍", "いいね"), ("🙆", "了解")],
    "だめ": [("🙅", "NG"), ("❌", "バツ"), ("👎", "よくない")],
    "ばつ": [("❌", "バツ"), ("✖️", "掛け算"), ("🙅", "NG")],
    "まる": [("⭕", "丸"), ("🔵", "青丸"), ("🔴", "赤丸"), ("⚪", "白丸"), ("⚫", "黒丸")],
    "ちぇっく": [("✅", "チェック"), ("☑️", "チェックボックス"), ("✔️", "チェックマーク")],
    "けいこく": [("⚠️", "警告"), ("🚨", "パトランプ"), ("❗", "びっくり")],
    "ちゅうい": [("⚠️", "注意"), ("❗", "びっくり"), ("👀", "注目")],
    "めも": [("📝", "メモ"), ("🗒️", "メモ帳"), ("📌", "ピン"), ("✏️", "鉛筆")],
    "ばぐ": [("🐛", "バグ"), ("🪲", "虫"), ("🔧", "修正"), ("🛠️", "ツール")],
    "ろけっと": [("🚀", "ロケット"), ("🛸", "UFO")],
    "げーむ": [("🎮", "コントローラー"), ("🕹️", "ジョイスティック"), ("👾", "インベーダー"), ("🎲", "サイコロ")],
    "おんがく": [("🎵", "音符"), ("🎶", "音符"), ("🎧", "ヘッドホン"), ("🎸", "ギター"), ("🎹", "ピアノ")],
    "かめら": [("📷", "カメラ"), ("📸", "フラッシュカメラ"), ("🎥", "ビデオカメラ")],
    "しゃしん": [("📸", "写真"), ("📷", "カメラ"), ("🖼️", "額縁")],
    "こーひー": [("☕", "コーヒー"), ("🧋", "タピオカ")],
    "らーめん": [("🍜", "ラーメン"), ("🍥", "なると")],
    "すし": [("🍣", "寿司"), ("🍙", "おにぎり")],
    "おにぎり": [("🍙", "おにぎり"), ("🍘", "せんべい")],
    "びーる": [("🍺", "ビール"), ("🍻", "乾杯")],
    "かんぱい": [("🍻", "乾杯"), ("🥂", "グラス乾杯"), ("🍺", "ビール")],
    "さくら": [("🌸", "桜"), ("🍡", "団子")],
    "たいよう": [("☀️", "太陽"), ("🌞", "太陽の顔"), ("🌅", "日の出")],
    "あめ": [("☔", "傘と雨"), ("🌧️", "雨雲"), ("💧", "しずく")],
    "ゆき": [("❄️", "雪の結晶"), ("⛄", "雪だるま"), ("☃️", "雪だるま")],
    "にじ": [("🌈", "虹")],
    "つき": [("🌙", "三日月"), ("🌕", "満月"), ("🌛", "月の顔")],
    "かみなり": [("⚡", "稲妻"), ("🌩️", "雷雲")],
    "はくしゅ": [("👏", "拍手"), ("🙌", "万歳")],
    "かんがえる": [("🤔", "考え中"), ("💭", "思考"), ("🧐", "じっくり")],
    "め": [("👀", "目"), ("👁️", "単眼")],
    "ひらめき": [("💡", "電球"), ("✨", "キラキラ")],
    "でんきゅう": [("💡", "電球")],
    "ぱそこん": [("💻", "ノートPC"), ("🖥️", "デスクトップPC"), ("⌨️", "キーボード")],
    "すまほ": [("📱", "スマホ"), ("📲", "スマホ")],
    "ほん": [("📚", "本"), ("📖", "開いた本"), ("📕", "赤い本")],
    "かぎ": [("🔑", "鍵"), ("🔒", "ロック"), ("🔓", "アンロック"), ("🔐", "鍵付きロック")],
    "とけい": [("⏰", "目覚まし時計"), ("🕒", "時計"), ("⏱️", "ストップウォッチ"), ("⏳", "砂時計")],
    "じかん": [("⏰", "時計"), ("⏳", "砂時計"), ("🕒", "3時")],
    "でんしゃ": [("🚃", "電車"), ("🚆", "列車"), ("🚅", "新幹線")],
    "くるま": [("🚗", "自動車"), ("🚙", "SUV"), ("🚕", "タクシー")],
    "ひこうき": [("✈️", "飛行機"), ("🛫", "離陸"), ("🛬", "着陸")],
    "きごう": [("→", "右矢印"), ("←", "左矢印"), ("↑", "上矢印"), ("↓", "下矢印"), ("★", "黒星"), ("☆", "白星"), ("※", "米印"), ("♪", "音符"), ("✅", "チェック"), ("⚠️", "警告")],
    "やじるし": [("→", "右矢印"), ("←", "左矢印"), ("↑", "上矢印"), ("↓", "下矢印"), ("⇒", "二重右矢印"), ("⇔", "双方向"), ("➡️", "右絵文字"), ("⬅️", "左絵文字")],
    # English shortcodes
    "smile": [("😊", "smile"), ("😄", "smile"), ("😀", "grinning"), ("😁", "grin")],
    "joy": [("😂", "joy"), ("🤣", "rofl")],
    "lol": [("😂", "joy"), ("🤣", "rofl"), ("😆", "laughing")],
    "sob": [("😭", "sob"), ("😢", "cry"), ("🥺", "pleading")],
    "cry": [("😢", "cry"), ("😭", "sob"), ("🥹", "holding back tears")],
    "fire": [("🔥", "fire"), ("❤️‍🔥", "heart on fire")],
    "heart": [("❤️", "red heart"), ("🩷", "pink heart"), ("💕", "two hearts"), ("💖", "sparkling heart"), ("🫶", "heart hands")],
    "rocket": [("🚀", "rocket")],
    "tada": [("🎉", "tada"), ("🎊", "confetti"), ("🥳", "party")],
    "party": [("🥳", "partying"), ("🎉", "tada"), ("🎊", "confetti")],
    "thumbsup": [("👍", "thumbs up"), ("👌", "ok")],
    "ok": [("👌", "ok"), ("🙆", "ok"), ("👍", "thumbs up"), ("✅", "check")],
    "check": [("✅", "check"), ("✔️", "check mark"), ("☑️", "ballot box")],
    "warning": [("⚠️", "warning"), ("🚨", "rotating light")],
    "bug": [("🐛", "bug"), ("🪲", "beetle")],
    "memo": [("📝", "memo"), ("📌", "pushpin")],
    "star": [("⭐", "star"), ("🌟", "glowing star"), ("✨", "sparkles")],
    "sparkles": [("✨", "sparkles"), ("🌟", "glowing star")],
    "cat": [("🐱", "cat"), ("🐈", "cat"), ("😺", "smiling cat"), ("🐾", "paw prints")],
    "dog": [("🐶", "dog"), ("🐕", "dog"), ("🐾", "paw prints")],
    "eyes": [("👀", "eyes")],
    "thinking": [("🤔", "thinking"), ("🧐", "monocle")],
    "pray": [("🙏", "pray"), ("🙇", "bow")],
    "clap": [("👏", "clap"), ("🙌", "raised hands")],
    "100": [("💯", "100")],
    "coffee": [("☕", "coffee")],
    "ramen": [("🍜", "ramen")],
    "sushi": [("🍣", "sushi")],
    "beer": [("🍺", "beer"), ("🍻", "beers")],
    "game": [("🎮", "video game"), ("🕹️", "joystick"), ("👾", "alien monster")],
    "music": [("🎵", "musical note"), ("🎶", "notes"), ("🎧", "headphone")],
    "wave": [("👋", "wave")],
    "salute": [("🫡", "saluting face")],
    "skull": [("💀", "skull"), ("☠️", "skull and crossbones")],
}

# Curated Japanese Kaomoji (顔文字) & ASCII emoticons
CURATED_KAOMOJI: dict[str, list[str]] = {
    "かおもじ": [
        "(´∀｀)", "(^_^)", "(；ω；)", "m(_ _)m", "(´･ω･｀)", "(・∀・)",
        "(*'▽'*)", "(｀･ω･´)", "orz", "ヽ(´▽｀)/", "(=^・^=)", "¯\\_(ツ)_/¯",
        "(≧▽≦)", "(;´Д｀)", "( ﾟдﾟ)", "(*ﾟ▽ﾟ)ﾉ", "( ´ ▽ ` )", "( ˘ω˘ )",
    ],
    "かお": ["(´∀｀)", "(^_^)", "(・∀・)", "(´･ω･｀)", "( ﾟдﾟ)"],
    "えがお": ["(´∀｀)", "(^_^)", "(*'▽'*)", "( ´ ▽ ` )", "(≧▽≦)", "(✿◠‿◠)"],
    "わら": ["(´∀｀)", "(≧▽≦)", "( *´艸｀)", "(^O^)", "(*^▽^*)", "(笑)"],
    "わらい": ["(´∀｀)", "(≧▽≦)", "( *´艸｀)", "(^O^)", "(*^▽^*)"],
    "ばくしょう": ["(≧▽≦)", "ﾟ(ﾟ´Д｀ﾟ)ﾟ", "(*≧∀≦*)", "ヽ(≧▽≦)ﾉ"],
    "くさ": ["( ´∀｀)", "(≧▽≦)", "( *´艸｀)"],
    "なき": ["(；ω；)", "(´；ω；｀)", "(T_T)", "(ToT)", "( ；∀；)", "(っω<`｡)"],
    "なく": ["(；ω；)", "(´；ω；｀)", "(T_T)", "( ；∀；)"],
    "かなしい": ["(´；ω；｀)", "(；ω；)", "(´・ω・｀)", "(´;ω;｀)"],
    "ぴえん": ["(🥺)", "(´；ω；｀)", "(；ω；)", "(´・ω・`)"],
    "しょぼん": ["(´・ω・｀)", "(´･ω･`)", "(´-ω-`)", "(_ _。)"],
    "おこ": ["(#ﾟДﾟ)", "(`Д´)", "(╬ﾟдﾟ)", "(-_-メ)", "ヽ(`Д´)ﾉ"],
    "いかり": ["(#ﾟДﾟ)", "(`Д´)", "(╬ﾟдﾟ)", "(-_-メ)", "ヽ(`Д´)ﾉ"],
    "おこる": ["(#ﾟДﾟ)", "(`Д´)", "(╬ﾟдﾟ)", "(-_-メ)"],
    "おどろき": ["( ﾟдﾟ)", "Σ(ﾟДﾟ)", "(ﾟдﾟ)！", "Σ(･ω･ﾉ)ﾉ!", "∑(ﾟДﾟ)"],
    "びっくり": ["Σ(ﾟДﾟ)", "( ﾟдﾟ)", "Σ(･ω･ﾉ)ﾉ!", "(ﾟдﾟ)！"],
    "あせ": ["(;´Д｀)", "(^_^;)", "(；・∀・)", "(´∀｀;)", "(;^ω^)"],
    "てれ": ["(*/ω＼*)", "(〃ﾉωﾉ)", "(*ﾉωﾉ)", "(●´ω｀●)", "(〃ω〃)"],
    "はーと": ["(♡˙︶˙♡)", "(*´Д｀*)", "( ˘ ³˘)♥", "(´▽`ʃ♡ƪ)"],
    "あい": ["(*´Д｀*)", "(♡˙︶˙♡)", "( ˘ ³˘)♥"],
    "すき": ["(*´Д｀*)", "(♡˙︶˙♡)", "(*'▽'*)"],
    "おつ": ["(´･ω･)_旦~~", "(｀･ω･´)ゞ", "m(_ _)m", "(*ﾟ▽ﾟ)ﾉ", "( ´∀｀)つ旦~~"],
    "おつかれ": ["(´･ω･)_旦~~", "(｀･ω･´)ゞ", "m(_ _)m", "( ´∀｀)つ旦~~", "お疲れ様です(｀･ω･´)ゞ"],
    "ありがとう": ["m(_ _)m", "(人´∀｀)", "(*´▽｀*)", "(*- -)(*_ _)", "(*'▽'*)"],
    "かんしゃ": ["m(_ _)m", "(人´∀｀)", "(*- -)(*_ _)"],
    "ごめん": ["m(_ _)m", "(_ _)", "orz", "_(._.)_", "(；´Д｀)"],
    "すみません": ["m(_ _)m", "(_ _)", "_(._.)_", "(；・∀・)"],
    "どげざ": ["m(_ _)m", "orz", "_(._.)_", "ｍ（＿　＿）ｍ"],
    "おめでとう": ["ヽ(´▽｀)/", "(∩´∀｀)∩", "☆*:.｡. o(≧▽≦)o .｡.:*☆", "(*ﾟ▽ﾟﾉﾉﾞ☆ﾊﾟﾁﾊﾟﾁ"],
    "いわい": ["ヽ(´▽｀)/", "(∩´∀｀)∩", "☆*:.｡. o(≧▽≦)o .｡.:*☆"],
    "ばんざい": ["ヽ(´▽｀)/", "\\(^o^)/", "(∩´∀｀)∩", "＼( 'ω')／"],
    "わーい": ["ヽ(´▽｀)/", "(∩´∀｀)∩", "ﾜｰｲヽ(ﾟ∀ﾟ)ﾒ(ﾟ∀ﾟ)ﾒ(ﾟ∀ﾟ)ﾉﾜｰｲ", "(*'▽'*)"],
    "やった": ["ヽ(´▽｀)/", "(∩´∀｀)∩", "٩( 'ω' )و", "(≧▽≦)"],
    "おはよう": ["(*ﾟ▽ﾟ)ﾉ", "(｡･ω･)ﾉﾞ", "( ´ ▽ ` )ﾉ", "(*'▽')ﾉ"],
    "こんにちは": ["(*ﾟ▽ﾟ)ﾉ", "(｡･ω･)ﾉﾞ", "( ´ ▽ ` )ﾉ"],
    "こんばんは": ["(*ﾟ▽ﾟ)ﾉ", "(｡･ω･)ﾉﾞ", "( ´ ▽ ` )ﾉ"],
    "ばいばい": ["(*ﾟ▽ﾟ)ﾉ", "( ´ ▽ ` )ﾉ", "( ^_^)/~~~", "(｡･ω･)ﾉﾞ"],
    "おやすみ": ["(-_-)zzz", "( ˘ω˘ )ｽﾔｧ", "(¦3[▓▓]", "(σω-)｡оﾟ"],
    "ねむい": ["( ˘ω˘ )", "(-_-)zzz", "(¦3[▓▓]", "(´ぅω・`)"],
    "りょうかい": ["(｀･ω･´)ゞ", "(￣^￣)ゞ", "(o´∀`)b", "(・∀・)b"],
    "おっけー": ["(｀･ω･´)ゞ", "(・∀・)b", "(b´∀｀)", "(o^-')b"],
    "いいね": ["(・∀・)b", "(b´∀｀)", "(*ﾟ▽ﾟﾉﾉﾞ☆ﾊﾟﾁﾊﾟﾁ", "(｀･ω･´)b"],
    "がんばれ": ["٩( 'ω' )و", "(*•̀ᴗ•́*)و ̑̑", "p(^-^)q", "ヾ(｀･ω･´)ﾉ"],
    "おうえん": ["٩( 'ω' )و", "(*•̀ᴗ•́*)و ̑̑", "p(^-^)q"],
    "ねこ": ["(=^・^=)", "(=^･ω･^=)", "(ΦωΦ)", "ฅ^•ﻌ•^ฅ", "(=｀ω´=)"],
    "いぬ": ["▼・ᴥ・▼", "U・x・U", "▽・ｗ・▽", "(∪・ω・)"],
    "くま": ["ʕ•ᴥ•ʔ", "ʕ •́؈•̀ ₎", "(*￣(ｴ)￣*)"],
    "うさぎ": ["(・x・)", "／(・x・)＼", "(*'×'*)"],
    "きらきら": ["(☆∀☆)", "(✧ω✧)", "☆彡", "(*ﾟ∀ﾟ*)"],
    "はてな": ["(´・ω・`)?", "(・_・?)", "(?_?)", "┐(´∀｀)┌"],
    "がーん": ["orz", "(´д｀||)", "(￣□￣;)", "il||li＿|￣|○il||li"],
    "どや": ["(｀・ω・´)", "(￣ー￣)ﾆﾔﾘ", "( ･´ｰ･｀)", "(｀･∀･´)"],
    "にやり": ["(￣ー￣)ﾆﾔﾘ", "(ΦωΦ)", "( *´艸｀)", "(￣▽￣)"],
    "もぐもぐ": ["(´～｀)", "(っ˘ڡ˘ς)", "(*´ч`*)", "(๑´ڡ`๑)"],
    "かんぱい": ["(*ﾟ▽ﾟ)ﾉ□☆□ヽ(ﾟ▽ﾟ*)", "( ´∀｀)つロ 乾杯！", "ヽ( ´ー)ﾉ□☆□ヽ(ー` )ﾉ"],
    "おわた": ["＼(^o^)／", "orz", "(´・ω・`)", "／(^o^)＼"],
    "ちーん": ["( ˘ω˘ )", "(´-ω-`)", "ﾁｰﾝ(-人-)"],
    "はくしゅ": ["(*ﾟ▽ﾟﾉﾉﾞ☆ﾊﾟﾁﾊﾟﾁ", "👏(・∀・)", "(ﾉﾟ▽ﾟ)ﾉ☆ﾊﾟﾁﾊﾟﾁ"],
    "shrug": ["¯\\_(ツ)_/¯", "┐(´∀｀)┌"],
    "tableflip": ["(╯°□°)╯︵ ┻━┻"],
    "unflip": ["┬─┬ノ( º _ ºノ)"],
    "lenny": ["( ͡° ͜ʖ ͡°)"],
    "disapprove": ["ಠ_ಠ"],
    "kaomoji": ["(´∀｀)", "(^_^)", "(；ω；)", "m(_ _)m", "¯\\_(ツ)_/¯", "(╯°□°)╯︵ ┻━┻"],
}


def kata_to_hira(s: str) -> str:
    out = []
    for ch in s:
        u = ord(ch)
        if 0x30A1 <= u <= 0x30F6:
            out.append(chr(u - 0x60))
        elif ch in ("・", "　", " "):
            continue
        else:
            out.append(ch)
    return "".join(out)


def is_all_hira(s: str) -> bool:
    return bool(s) and all((0x3041 <= ord(c) <= 0x3096) or c == "ー" for c in s)


def normalize_emoji(cp: str) -> str:
    if len(cp) == 1 and ord(cp) in NEEDS_VS16:
        return cp + "\uFE0F"
    return cp


def is_real_emoji(cp: str) -> bool:
    if not cp:
        return False
    # Exclude ASCII punctuation, Latin, digits, skin-tone standalone modifiers
    if len(cp) == 1:
        u = ord(cp)
        if u < 0x2000 or (0x1F3FB <= u <= 0x1F3FF):
            return False
        # Exclude plain arrows/brackets/currency/math punctuation that aren't emojis
        if (0x2000 <= u <= 0x25FF) and u not in NEEDS_VS16 and u not in (0x231A, 0x231B, 0x23E9, 0x23EA, 0x23EB, 0x23EC, 0x23F0, 0x23F3):
            return False
    return True


def build_kanji_to_hira() -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not JMDICT_PATH.exists():
        return mapping
    with gzip.open(JMDICT_PATH, "rb") as gz:
        for _, elem in ET.iterparse(gz, events=("end",)):
            if elem.tag != "entry":
                continue
            kebs = [k.text.strip() for k in elem.findall("./k_ele/keb") if k.text]
            rebs = [r.text.strip() for r in elem.findall("./r_ele/reb") if r.text]
            if kebs and rebs:
                h = kata_to_hira(rebs[0])
                if is_all_hira(h):
                    for keb in kebs:
                        if keb not in mapping:
                            mapping[keb] = h
            elem.clear()
    return mapping


def parse_cldr(path: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    kw_map: dict[str, list[str]] = {}
    tts_map: dict[str, str] = {}
    if not path.exists():
        return kw_map, tts_map
    tree = ET.parse(path)
    for ann in tree.findall(".//annotation"):
        cp = ann.attrib.get("cp", "")
        if not is_real_emoji(cp):
            continue
        em = normalize_emoji(cp)
        txt = (ann.text or "").strip()
        if not txt:
            continue
        if ann.attrib.get("type") == "tts":
            tts_map[em] = txt
        else:
            kws = [k.strip() for k in txt.split("|") if k.strip()]
            kw_map[em] = kws
    return kw_map, tts_map


def main() -> None:
    ja_kw, ja_tts = parse_cldr(CLDR_DIR / "ja.xml")
    ja_d_kw, ja_d_tts = parse_cldr(CLDR_DIR / "ja_derived.xml")
    en_kw, en_tts = parse_cldr(CLDR_DIR / "en.xml")

    # Merge derived (flags, keycaps, etc.) without overwriting base
    for em, kws in ja_d_kw.items():
        if em not in ja_kw:
            # Skip skin-tone variants to avoid cluttering candidates with 5 duplicate skin tones!
            if any(0x1F3FB <= ord(c) <= 0x1F3FF for c in em):
                continue
            ja_kw[em] = kws
            if em in ja_d_tts:
                ja_tts[em] = ja_d_tts[em]

    kanji_map = build_kanji_to_hira()
    print(f"Loaded CLDR ja={len(ja_kw)} emojis, en={len(en_kw)} emojis, JMdict kanji->hira={len(kanji_map)}")

    # key -> list[(score, emoji, name)]
    emoji_by_key: dict[str, dict[str, tuple[float, str]]] = defaultdict(dict)
    kaomoji_by_key: dict[str, list[str]] = defaultdict(list)

    def add_emoji(key: str, em: str, name: str, score: float) -> None:
        prev = emoji_by_key[key].get(em)
        if prev is None or score > prev[0]:
            emoji_by_key[key][em] = (score, name)

    # 1. Index CLDR Japanese keywords + TTS names
    for em, kws in ja_kw.items():
        tts = ja_tts.get(em, kws[0] if kws else "")
        # Prefer exact TTS match over generic keywords
        all_terms = [(tts, 3.0)] + [(k, 1.5) for k in kws]
        for term, base_sc in all_terms:
            if not term:
                continue
            # Convert to hiragana directly or via JMdict kanji lookup
            h = kata_to_hira(term)
            if not is_all_hira(h):
                h = kanji_map.get(term, "")
                # Also try stripping trailing `の顔` / `マーク`
                if not h and term.endswith("の顔"):
                    h = kanji_map.get(term[:-2], kata_to_hira(term[:-2]))
                elif not h and term.endswith("マーク"):
                    h = kanji_map.get(term[:-3], kata_to_hira(term[:-3]))
            if is_all_hira(h) and 2 <= len(h) <= 14:
                # Slightly penalize overly generic words like `かお` / `きごう` / `どうぶつ`
                pen = -0.8 if h in ("かお", "きごう", "どうぶつ", "たべもの", "ひと", "て", "まる") else 0.0
                # Penalize ZWJ complex multi-person sequences slightly so clean base emojis rank first
                zwj_pen = -0.3 * em.count("\u200d")
                add_emoji(h, em, tts[:18], base_sc + pen + zwj_pen)

    # 2. Index CLDR English shortcodes (single clean ASCII words >= 2 chars)
    ascii_word_re = re.compile(r"^[a-z0-9_]{2,18}$")
    for em, kws in en_kw.items():
        tts = en_tts.get(em, "")
        ja_name = ja_tts.get(em, tts)[:18]
        # TTS exact single-word match gets highest priority
        tts_slug = tts.lower().replace(" ", "_")
        if ascii_word_re.match(tts_slug):
            add_emoji(tts_slug, em, ja_name or tts, 4.0)
        for k in kws:
            kl = k.lower().replace(" ", "_")
            if ascii_word_re.match(kl):
                add_emoji(kl, em, ja_name or tts, 1.5 - 0.3 * em.count("\u200d"))

    # 3. Merge curated emojis at unbeatable top ranks!
    for key, items in CURATED_EMOJIS.items():
        for idx, (em, name) in enumerate(items):
            add_emoji(key, em, name, 1000.0 - idx * 5.0)

    # 4. Merge curated kaomoji!
    for key, items in CURATED_KAOMOJI.items():
        for km in items:
            if km not in kaomoji_by_key[key]:
                kaomoji_by_key[key].append(km)

    # 5. Write sorted TSV
    all_keys = sorted(set(emoji_by_key.keys()) | set(kaomoji_by_key.keys()))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with OUT_PATH.open("w", encoding="utf-8") as f:
        f.write("# suzuri-ime Emoji & Kaomoji lexicon (Unicode CLDR Unicode-3.0 + curated Kaomoji)\n")
        f.write("# key<TAB>emoji;name|...<TAB>kaomoji|...\n")
        for key in all_keys:
            em_items = sorted(emoji_by_key.get(key, {}).items(), key=lambda kv: (-kv[1][0], kv[0]))[:16]
            em_str = "|".join(f"{em};{name.replace('|', '').replace(';', '').replace(chr(9), '')}" for em, (_, name) in em_items)
            km_str = "|".join(k.replace("|", "").replace("\t", "") for k in kaomoji_by_key.get(key, [])[:18])
            if not em_str and not km_str:
                continue
            f.write(f"{key}\t{em_str}\t{km_str}\n")
            n_written += 1

    sz_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"Wrote {OUT_PATH} ({sz_kb:.1f} KB, {n_written} keys)")


if __name__ == "__main__":
    main()
