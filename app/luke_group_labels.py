"""Multilingual group-speaker label detection and merge-permission guards."""

import re
import unicodedata

from english_noun_heads import HUMAN_ROLE_NOUNS
from lazy_regex import lazy_compile
from luke_identity_keys import (
    _fold_optional_accent,
    _identity_key,
    get_case_folded,
    get_normalized_speaker_label,
)
from silent_word_characters import remove_silent_word_characters




_GROUP_KEYWORD_RE = lazy_compile(r"\b(DUAL|CHORUS|TWINS|CROWD|GROUP|UNISON|BOTH|EVERYONE|TOGETHER|VOICES)\b")

# Singular person nouns that HUMAN_ROLE_NOUNS lacks. Saved chunk layouts depend on that set, so add new nouns here.
# Leave out a noun that can also name a group, a plural or a count: VOICE, HEAD, HOST, YOUTH, CHIEF, COUNT, TENOR.
_EXTRA_PERSON_NOUNS = frozenset("""
    agent banker baron bartender boss captain chairman coach coachman colonel conductor director doctor driver duchess
    duke elder engineer fellow footman founder genius gentleman governor guide heckler heiress hero hostess jester king
    lad lady landlady landlord leader lieutenant lord manager master member minister newcomer official owner peasant
    person photographer pickpocket president prince princess prisoner queen reporter schoolmaster scout secretary
    soloist speaker spokesman superintendent tinker
""".split())

# Each word of a label that mentions a group becomes one letter: N person noun, T title, D determiner, P preposition,
# K or C group word. "-" is a counting word, which keeps the group answer wherever it stands.
_LABEL_WORD_CLASSES = {
    # GUARD can be a body of guards. The other four are plurals.
    **{noun.upper(): "N" for noun in _EXTRA_PERSON_NOUNS | (
        HUMAN_ROLE_NOUNS - {"children", "guard", "men", "people", "women"})},
    **dict.fromkeys("MR MR. MRS MRS. MS MS. MISS DR DR. SIR".split(), "T"),
    **dict.fromkeys("THE A AN THIS THAT MY YOUR HIS HER OUR THEIR".split(), "D"),
    # The prepositions in cast_list, without WITH and BY: those can bring in a second speaker.
    **dict.fromkeys("OF IN FROM ON AT FOR TO WITHOUT INTO ONTO UPON OVER UNDER NEAR BEHIND BESIDE ABOUT AROUND "
                    "BETWEEN THROUGH".split(), "P"),
    **dict.fromkeys("TWINS CROWD GROUP".split(), "K"),
    "CHORUS": "C",
    # A test checks these against the number tables in cast_list. ONE is left out: ONE MAN IN THE CROWD is one person.
    **dict.fromkeys("EVERY EACH ANY NO EITHER NEITHER ALL SOME SEVERAL MANY FEW MOST THESE THOSE WHICHEVER WHATEVER "
                    "MULTIPLE VARIOUS NUMEROUS SUNDRY COUPLE ZERO TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN "
                    "TWELVE THIRTEEN FOURTEEN FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN TWENTY THIRTY FORTY FIFTY "
                    "SIXTY SEVENTY EIGHTY NINETY DOZEN HUNDRED THOUSAND MILLION BILLION TRILLION QUADRILLION "
                    "QUINTILLION SEXTILLION SEPTILLION OCTILLION NONILLION DECILLION".split(), "-"),
}
# The head is a title and a name, or a person noun after at most a determiner, an owner and one describing word.
# Only objects may follow: OF THE OLD KING, IN THE CHORUS, IN CROWD. "IN CHORUS" means people speak together. A word
# right before the group word can be part of a group's name: THE MAN IN THE MOON GROUP.
_ONE_PERSON_SHAPE_RE = lazy_compile(r"(?:T[NW]|D?(?:[NTW]?O)?W?N|DNN)(?:P(?:D[LNW]{1,2}|DC|D?K))*")


def _get_label_word_class(word):
    """Return a word's letter from the table. Other words are O for an owner, L for a plural look or W if plain.
    A word with any other character, with a group word inside it, or made of counting words is "-"."""
    stem = re.sub(r"'S?\Z", "", word)
    kind = _LABEL_WORD_CLASSES.get(stem)
    if kind is None:
        if not re.fullmatch(r"[A-Z]+(?:-[A-Z]+)*", stem) or _GROUP_KEYWORD_RE.search(stem):
            return "-"
        if "-" in stem and all(part == "ONE" or _LABEL_WORD_CLASSES.get(part) == "-" for part in stem.split("-")):
            return "-"      # TWENTY-ONE, but not TWO-FACED or TWENTY-FIRST
        kind = "L" if re.search(r"(?:[A-RTV-Z]S|MEN|CHILDREN|PEOPLE)\Z", stem) else "W"
    return kind if stem == word else "O"


def _is_one_person_label(label):
    """True if an upper-case label that mentions a group clearly names one person, as in 'A MAN IN THE CROWD'."""
    words = label.replace("\u2019", "'").split()
    shape = "".join(map(_get_label_word_class, words))
    # THE MOTHER FATHER is two people. ELDER and FELLOW only describe the noun after them.
    if shape.startswith("DNN") and words[1] not in ("ELDER", "FELLOW"):
        return False
    return bool(_ONE_PERSON_SHAPE_RE.fullmatch(shape))


_ASCII_GROUP_SEPARATORS = ("/", "&", "+")
_GROUP_ALWAYS_SEPARATORS = _ASCII_GROUP_SEPARATORS + ("／", "＆", "＋")
# A middle dot can join parts of one name. Treat katakana and initials as evidence for that reading.
_MIDDLE_DOT_RE = lazy_compile("[\u30fb\uff65]")
_FOREIGN_NAME_PART_RE = lazy_compile("[\u30a1-\u30fa\u30fc-\u30fe\uff66-\uff9f]|^.?$")
# A Chinese transliteration sometimes uses the Japanese dot instead of ·.
# Look for two distinct transcription syllables in one part. 李华・张华 shares just 华. A recognized full name can contain two, as in 刘德华.
_ZH_TRANSCRIPTION_SYLLABLES = frozenset(
    "阿埃艾爱愛奥奧安昂巴贝貝比宾賓波布查丹德迪顿頓多尔爾法菲夫弗福格哈赫华華吉杰傑卡凯凱科克肯拉莱萊兰蘭"
    "雷勒莉丽麗里利廉卢盧罗羅洛马馬玛瑪梅米姆娜尼诺諾帕佩普乔喬契萨薩莎史斯索塔特托瓦威维維沃希亚亞伊约約泽澤兹茲")
_HAN_NAME_PART_RE = lazy_compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
# Two familiar family names can form a pair. A family and a given name form one speaker.
_JA_STANDALONE_SURNAMES = frozenset(
    ("佐藤 鈴木 高橋 田中 山本 山田 渡辺 伊藤 中村 加藤 清水 三浦 金子 久保 佐々木 吉田 斎藤 斉藤 池田 "
     "松本 井上 山口 木村 阿部 山崎 中島 前田 後藤 岡田 中川 石井 福田 太田 西村 坂本 青木 近藤 "
     "村上 藤田 橋本 山下 岡本 長谷川 藤井 松田 小川 中野 佐野 小野 原田 和田 石田 小林 石川 遠藤 藤原 "
     # These end like a given name: 松平・太郎 is one person.
     "松平 相馬 有馬 但馬 対馬 朝比奈 庄司 中里 大平 小平 安里 古里 尼子 益子 佐治 高平 富平 永里 吉里 米里 庄子 "
     "織田 豊臣 徳川 武田 上杉 明智 真田 伊達 毛利 島津 宮本 工藤 斎木 竹内 森田 柴田 酒井 横山 内田 高木 安藤 丸山 今井 "
     "河野 大野 菅原 千葉 野口 松井 渡部 服部 福島 星野 桜井 新井 上田 杉山 大塚 平野 増田 小島 坂田 志村 "
     "中山 宮崎 谷口 高田 藤本 村田 上野 松浦 平塚 吉村 野村 大西 杉本 古川 市川 小松 島田 高野 水野 吉川 "
     "山内 西田 菊地 西川 北村 浜田 安田 川口 平田 田村 小田 森下 石橋 中田 小池 浅野 大久保 熊谷 荒木 野田 "
     "川村 広瀬 大谷 尾崎 田辺 永田 松村 望月 内藤 菅野 久保田 河村 北川 吉岡 小山 大島 田口 三好 早川 岩田").split()
)
# A title can stand before the dot: 課長補佐・鈴木一郎, 大学教授・张爱玲. A long label is therefore no evidence of a name.
# Ask for a known family name in front. 石川県知事 and 山口組長 are titles.
# Exclude ヵ/ヶ (U+30F5/U+30F6) so place-name suffixes do not look like katakana given names (#4340).
_JA_FULL_NAME_RE = lazy_compile(
    f"(?!伊達[男女者])(?:{'|'.join(sorted(_JA_STANDALONE_SURNAMES, key=lambda s: (-len(s), s)))})"
    r"(?![県市町村区城組家藩])(?:[一-龯々ぁ-ん]{1,3}|[\u30a1-\u30f4\u30f7-\u30fa\u30fc]{2,6})"
)
_ZH_COMPOUND_SURNAME = "欧阳|歐陽|司马|司馬|诸葛|諸葛|上官"
# 程序员, 史学家 and 万事通 start with a rare family name too. So a full name must start with one of these.
_ZH_FULL_NAME_RE = lazy_compile(
    f"(?:(?:{_ZH_COMPOUND_SURNAME})[一-龯]{{1,2}}"
    "|[王李张張刘劉陈陳杨楊黄黃赵趙吴吳周徐孙孫马馬朱胡郭何林罗羅郑鄭梁谢謝宋许許韩韓冯馮邓鄧程曹彭曾肖蕭萧袁潘蒋蔣蔡余杜叶葉苏蘇"
    "魏吕呂丁沈姚卢盧姜崔谭譚陆陸汪廖贾賈韦韋邹鄒孟秦邱尹薛贺賀顾顧龚龔邵钱錢关關][一-龯]{2})"
)
# A noun can end like a given name: 元夫, 婿養子, 长子, 小舅子. A name can end like a role: 健人, 隼人. So each side of a dot
# must be a word from a short list. Any other word proves nothing, and the label then stays one person as before #3588.
_JA_GIVEN_START = (
    "幸裕良文清佳和秀勇優真俊友英洋広由春信正美茂忠利理眞尚宏浩克康勝芳晴龍徳久明松義昌弘哲孝純悠昭道成光一恵隆恭豊圭"
    "健智敏武治栄知竜富祐雅三静重淳雄寛泰満善政嘉千直伸保吉史章喜寿恒秋邦敬晃博修敦憲祥輝愛菊実佑里照建靖順京啓郁達朝"
    "藤常陽聖繁安剛辰盛貴誠功守慶将留仁幹典朋賢紀周貞篤雪景麻捷基鈴晶逸拓綾時庸玲充進米聡彰欣慎益淑房顕経潤亮匡禎香桃"
    "節謙高桂東礼寅琢彦彩夏福悦育諒志翔暢鶴佐耕晋得沙範素則永亀花涼廣数睦岩源徹儀麗加滋浅瑞薫平宣惠紘皓榮梨奈太澄衛弥"
    "昇亜延庄壽結梅総菜"
)
_JA_PERSON_NAME_RE = lazy_compile(
    # These words from the lists are nouns too. The last line has このこ and むすこ written with 子.
    "(?!(?:丈夫|勇夫|太夫|太子|太太|英雄|花郎|義子|実子|孝子|季子|里子|三子|可愛子|三助|高一|与太郎?"
    "|[こあどそ]の子|(?:わが|よい|いい|むす|ふた|すて|まい)子)$)"
    f"(?:[{_JA_GIVEN_START}][子介助馬美香奈恵雄彦一夫治也太輝菜乃里樹司平夏織衣]"
    f"|[{_JA_GIVEN_START}][{_JA_GIVEN_START}日々][子美香奈恵菜里織衣]|[{_JA_GIVEN_START}]?[一二三四五六七八九十太次史士志吾悟]郎"
    f"|[{_JA_GIVEN_START}]之[介助]|大[介助輝樹]|[ぁ-ん]{{1,2}}子)"
)
_ZH_DOT_SURNAMES = frozenset("王李张張刘劉陈陳杨楊黄黃赵趙吴吳周徐孙孫马馬朱胡郭郑鄭谢謝杜曹钱錢关關崔贺賀许許")
_ZH_SHORT_NAME_RE = lazy_compile(f"[{''.join(sorted(_ZH_DOT_SURNAMES))}][一-龯]")
# These nouns start with a family name. Keep names like 周树人, and titles after a name like 李夫人 and 王大人.
_ZH_PERSON_NOUN_RE = lazy_compile(
    "王[后妃爷爺子女族者母父兄弟上侯公将將国國储儲臣親孙孫姫姬]|[孙孫][子女儿兒娘媳婿婆]|[马馬][夫贼賊方丁主喰子倌匪帮幫贩販童仔弁番借]"
    "|[胡朱黄黃][人兵匪商僧女姬儿兒巾士童牛毛]|[谢謝贺賀]客|[赵趙郑鄭陈陳吴吳][人兵军軍]|[关關][兵吏员員]|曹[长長士司]|周公|徐娘"
    "|[一-龯]{2}[家者子员員匠兵贼賊]|[一-龯][^夫大树樹]人|[一-龯][^大]夫|[一-龯]帮主|曾祖[父母]|王太[后妃]|林务官|黄[花脸][女婆]"
)
_INDEXED_SPEAKER_RE = lazy_compile(r"[一-龯々]+(?:[A-Za-zＡ-Ｚａ-ｚ]|\d+)|[一-龯々]{2,}[甲乙丙丁]")      # Not 园丁 or 马丁.
_JA_HONORIFIC_ENDINGS = ("さん", "さま", "ちゃん", "くん", "様", "君", "氏", "先輩", "せんぱい", "先生", "せんせい", "殿")
_JA_EXPLICIT_SINGLE_COUNT_RE = lazy_compile(r"(?<![0-9一二三四五六七八九十百千])(?:ひとり|[一1][人名])$")
_HAS_CJK_OR_KANA_RE = lazy_compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_HAS_HANGUL_RE = lazy_compile(r"[\uac00-\ud7a3]")
_HAS_CJK_KANA_OR_HANGUL_RE = lazy_compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3]")
_HAS_LATIN_OR_CYRILLIC_RE = lazy_compile(r"[A-Za-z\u00c0-\u024f\u0400-\u04ff]")
_CJK_COMMA_RE = lazy_compile(r"[,，]")
_CJK_EPITHET_PREFIX_RE = lazy_compile(r"^(?:外号|绰号|昵称|别名|通称|別名|あだ名)")
_KO_PAREN_TAG_RE = lazy_compile(
    r"(?:\(\s*(?:합창|전원|모두|함께|다함께|같이|군중)\s*\)"
    r"|\uff08\s*(?:합창|전원|모두|함께|다함께|같이|군중)\s*\uff09)"
)
_KO_GROUP_WORDS = frozenset((
    "모두 전원 여러분 군중 관중 청중 무리 쌍둥이 부부 부모 부모님 남매 형제 자매 모녀 "
    "가족 일행 기사단 경비대 군대 합창 합창단 함께 일동 그들 우리들 너희들 저희들 다들 모두들"
).split())
# Singular Korean words/names ending in 들 (plus *아들 = son handled structurally so 아들들 stays plural).
_KO_SINGULAR_DEUL_WORDS = frozenset("버들 산들 한들 바들 구들 반들 보들 오들 가들".split())
_KO_SINGULAR_DEUL_GIVEN_NAMES = frozenset("산들 버들 한들 보들".split())
_KO_SINGULAR_DEUL_COMPOUNDS = frozenset("실버들 능수버들 수양버들 갯버들 들버들".split())
_KO_PLURAL_DEUL_EXCEPTIONS = frozenset("나한들 선한들 천한들 진보들".split())
_KO_SURNAMES = frozenset((
    "김 이 박 최 정 강 조 윤 장 임 한 오 서 신 권 황 안 송 전 홍 유 고 문 양 손 배 백 허 남 심 노 하 "
    "곽 성 차 주 우 구 민 류 나 진 지 엄 채 원 천 방 공 현 함 변 염 여 추 도 소 석 선 설 마 길 연 위 "
    "표 명 기 반 왕 금 옥 육 인 맹 제 모 탁 국 어 은 편 용"
).split())
_KO_COMPOUND_SURNAMES = frozenset("남궁 황보 제갈 선우 독고 사공 서문".split())
_KO_JOB_ENDINGS = ("장이", "쟁이", "꾼", "사", "관", "장군", "대장", "단장", "학생", "작가", "술가")
_KO_JOB_OR_ROLE_NOUNS = frozenset((
    "목수 상인 시인 장인 주인 안주인 여주인 안내인 관리인 대리인 증인 죄인 범인 하인 군인 "
    "주인공 목공 석공 직공 공무원 경비원 연구원 은행원 사무원 회사원 종업원 판매원 승무원 간호원 "
    "구조원 직원 점원 선원 대원 요원 회원 의원 기자 학자 환자 제자 과학자 지휘자 성직자 도망자 "
    "생존자 여행자 방문자 목격자 지도자 노동자 근로자 통역자 감시자 대표자 책임자 후계자 관계자 "
    "하녀 시녀 시종 귀족 농민 평민 주민 시민 승려 수녀 무사 도적 해적 산적 도둑 용병 경비 문지기 "
    "거지 손님 이웃 선배 후배 동료 부하 상사 선수 가수 포수 조수 죄수 간수 운전수 "
    "부대장 부선장 부단장 부교장 부사장 부팀장 부회장 부촌장 "
    "농부 어부 광부 목부 우체부 인부 마부 주부 간부 차부 "
    "신입생 재학생 졸업생 수강생 연습생 훈련생 수련생 실습생 수험생 고시생 의대생 법대생 문하생 "
    "화가 소설가 정치가 음악가 탐험가 모험가 건축가 조각가 사진가 사상가 철학가 역사가 평론가 "
    "비평가 연설가 교육가 사업가 기업가 자선가 발명가 여행가 등산가 수집가 미식가 전문가 전략가 "
    "혁명가 운동가 활동가 격투가 도예가 서예가 무용가 성악가 연주가 작곡가 번역가 만화가 수필가 "
    "방문객 여행객 관광객 승객 고객 관객 하객 과객 자객 검객 협객 식객 문객 "
    "왕비 황후 비서 신부님 아가씨 도련님 부인 마님 영감 나리"
).split())
# Kinship and demographic speaker nouns that stay two-speaker groups when paired with another speaker or role (#4820).
_KO_PERSON_ROLE_NOUNS = frozenset((
    "형 오빠 언니 누나 동생 남동생 여동생 어머니 아버지 엄마 아빠 아내 남편 아들 딸 "
    "할아버지 할머니 삼촌 이모 고모 숙부 조부 사촌 시어머니 시아버지 며느리 사위 "
    "신랑 신부 소년 소녀 아이 어린이 노인 청년 처녀 총각 남자 여자 여인 사내 "
    "아저씨 아줌마 아주머니"
).split())
_MULTILINGUAL_PAREN_TAG_RE = lazy_compile(
    r"(?:\(\s*(?:合唱|齐声|齊聲|合声|合聲|斉唱|全員|全员|众人|眾人|みんな|二人|两人|兩人|一起|共同|"
    r"双人|雙人|多人|複数|群衆|群众|CHŒUR|CHOEUR|CHOR|CORO|ХОР|ХОРОМ|TOUS|TOUTES|ENSEMBLE|UNISSON|"
    r"ALLE|ZUSAMMEN|GEMEINSAM|EINSTIMMIG|TODOS|TODAS|JUNTOS|JUNTAS|UNÍSONO|UNISONO|ВСЕ|ВМЕСТЕ|"
    r"УНИСОН|TUTTI|TUTTE|INSIEME)\s*\)"
    r"|\uff08\s*(?:合唱|齐声|齊聲|合声|合聲|斉唱|全員|全员|众人|眾人|みんな|二人|两人|兩人|一起|共同|"
    r"双人|雙人|多人|複数|群衆|群众|CHŒUR|CHOEUR|CHOR|CORO|ХОР|ХОРОМ|TOUS|TOUTES|ENSEMBLE|UNISSON|"
    r"ALLE|ZUSAMMEN|GEMEINSAM|EINSTIMMIG|TODOS|TODAS|JUNTOS|JUNTAS|UNÍSONO|UNISONO|ВСЕ|ВМЕСТЕ|"
    r"УНИСОН|TUTTI|TUTTE|INSIEME)\s*\uff09)"
)
_CJK_CONJUNCTION_RE = lazy_compile(r"以及|および|及び|ならびに|並びに|[和与與及跟と]")
# 和 and 与 are also part of names and words: 佐々木与次郎, 佐藤和佳奈, 古埃及女王. So a person must follow: a frequent
# family name, 老王 or 小李, or (not after 及) a noun for a person.
_ZH_PERSON_START_RE = lazy_compile(
    "[王李张張刘劉陈陳杨楊黄黃赵趙吴吳周徐孙孫马馬朱胡郭何高林罗羅郑鄭梁谢謝宋唐许許韩韓冯馮邓鄧曹彭曾肖蕭萧田董袁潘于蒋蔣蔡余杜"
    "叶葉程苏蘇魏吕呂丁任沈姚卢盧姜崔钟鐘谭譚陆陸汪范金石廖贾賈韦韋付方白邹鄒孟熊秦邱江尹薛闫閻段雷侯龙龍史陶黎贺賀顾顧毛郝龚龔"
    f"邵万萬钱錢严嚴覃武戴莫孔向汤湯关關鲁魯施洪倪老小阿他她我你]|{_ZH_COMPOUND_SURNAME}"
    "|[一两兩二三四五六七八九十几幾1-9][个個名位]")
_ZH_PERSON_END_RE = lazy_compile("(?:[兵士人尚王后母父亲親长長师師爷爺]|公主|女儿|女兒|儿子|兒子|孩子|[男女][子孩])$")
# Require a person, not just an ending shared with adjectives like 迷人 and 修长.
_ZH_LISTED_PERSON_RE = lazy_compile(
    "(?:[兵士王后母父师師爷爺员員者民们們男女军軍官客匠徒仆僕僧]|[猎獵老商妇婦夫主仆僕军軍客]人|[船班校队隊村组組][长長]"
    "|和尚|[父母][亲親]|公主|[女儿兒孩][儿兒子]|孩|[学學医醫先]生|小姐|太太)$"
    f"|^[老小阿][{''.join(sorted(_ZH_DOT_SURNAMES))}]$|^[一两兩二三四五六七八九十几幾1-9][个個名位]"
)
# These describe, although they start like a name or end like a noun for a person.
_ZH_PERSON_LIKE_ADJECTIVES = frozenset((
    "好客 爱民 愛民 亲民 親民 落后 落後 马虎 馬虎 周到 周正 周密 周全 谢顶 謝頂 关切 關切 张狂 張狂 张扬 張揚 黄瘦 黃瘦 胡闹 胡鬧 郑重 鄭重"
).split())
_JA_NA_ADJECTIVES = frozenset((
    "無口 冷静 沈着 冷酷 陽気 陰気 元気 内気 温厚 温和 誠実 頑固 短気 傲慢 強欲 臆病 真面目 不真面目 生真面目 几帳面 無愛想 無表情 "
    "大柄 小柄 細身 長身 色白 色黒 病弱 屈強 寡黙 聡明 優雅 上品 下品 親切 正直 純粋 乱暴 残忍 冷淡 気弱 勝気 能天気"
).split())
# 若い and 静かで describe. あおい and まい can be names, so a short modifier needs a kanji.
_JA_LISTED_MODIFIER_RE = lazy_compile(
    "(?=.*[一-龯]|.{4})[一-龯々ぁ-んァ-ヺー]+(?:[いくてでのなうぐすつぬふぶむる]|くも)|[ぁ-ん]*[一-龯々][一-龯々ぁ-ん]*た"
)
_JA_REPEATED_MODIFIER_RE = lazy_compile(r"([ぁ-んァ-ヺー]{2})\1")
_ZH_WORD_WITH_CONJUNCTION_RE = lazy_compile(
    "(?<=[温溫柔缓緩祥随隨谐諧共饱飽总總调調])和|和[尚善蔼藹睦气氣国國平服事]|(?<=高)跟鞋|"
    "(?<=[埃普])及|及[时時格]|(?<=[参參])[与與]|[与與][謝谢]野")
_CJK_PAIR_ATOMS = frozenset("他她我你男女父母兄弟姐妹")
# Two of these beside a dot are two people. Trades are left out: 作家・詩人 and 俳優・歌手 can be one person.
_CJK_DOT_ROLES = _CJK_PAIR_ATOMS | frozenset((
    "娘 息子 姫 王 王子 王女 王妃 国王 國王 女王 王后 皇帝 皇后 公主 勇者 魔王 师父 師父 師匠 弟子 徒弟 上司 部下 新郎 新婦 新娘 花婿 花嫁 "
    "姉 丈夫 妻子 夫 妻 未婚夫 未婚妻 儿子 兒子 女儿 女兒 父亲 父親 母亲 母親 祖父 祖母 爷爷 爺爺 奶奶 爸爸 妈妈 媽媽 哥哥 弟弟 姐姐 妹妹 "
    "老师 老師 学生 學生 先生 生徒 男人 女人 男子 女子 少年 少女 男孩 女孩 男孩子 女孩子 男の子 女の子 御曹司 売り子 生徒会長 副会長 "
    "太太 姨太太 老太太 老头子 老頭子 老婆子 老头 老頭 老太婆 老汉 老漢 老奶奶 老爷爷 老爺爺 老婆 "
    "英雄 許嫁 大夫 农夫 農夫 小伙子"
).split())
# Pair bare jobs with jobs only. 王 is a king in 王・王妃 but a surname in 课长・王.
_CJK_DOT_JOBS = frozenset("部長 課長 社長 医者 看護師 店長 课长 部长 局长 处长".split())
# Bare titles/roles/occupations that can follow a single person's name after a comma (太郎、隊長, 张三，队长, 김철수, 대장).
_CJK_APPOSITIVE_TITLES = _CJK_DOT_JOBS | frozenset((
    "隊長 副隊長 団長 副団長 船長 校長 班長 組長 村長 町長 市長 院長 会長 副会長 係長 所長 署長 館長 園長 議長 総長 "
    "長官 大臣 首相 大統領 知事 将軍 大佐 中佐 少佐 大尉 中尉 少尉 曹長 軍曹 伍長 騎士 剣士 魔導師 魔法使い 探偵 刑事 巡査 警部 "
    "医師 博士 教授 准教授 講師 教師 先生 師匠 大師 国王 王 女王 皇帝 皇后 王子 王女 姫 公爵 侯爵 伯爵 子爵 男爵 領主 当主 家老 "
    "司祭 神父 牧師 僧侶 住職 巫女 執事 メイド 侍女 護衛 番人 門番 店主 主人 女将 大将 親方 作家 画家 詩人 歌手 俳優 弁護士 検事 "
    "記者 編集長 監督 コーチ キャプテン リーダー マスター オーナー ボス "
    "队长 副队长 团长 船长 校长 班长 村长 镇长 市长 院长 会长 经理 总经理 主管 主任 老板 掌柜 大人 将军 上校 中校 少校 上尉 "
    "警官 警长 侦探 医生 大夫 教授 博士 老师 师父 师傅 国王 皇帝 皇后 王子 公主 公爵 侯爵 伯爵 男爵 领主 骑士 管家 神父 牧师 "
    "长老 首领 头领 领袖 指挥官 司令 大将 中将 少将 作家 诗人 画家 "
    "대장 선장 단장 교장 교수 박사 선생 선생님 사장 부장 과장 팀장 반장 촌장 시장 원장 회장 왕 여왕 황제 왕자 공주 기사 탐정 형사 의사 장군 집사 주인 스승"
).split())
_JA_SPOKEN_ROLES = _CJK_DOT_ROLES | _CJK_DOT_JOBS | frozenset("嬢 奥 神 客 旦那 運転手 隊長 校長 船長 刑事 巡査".split())
# Role nouns that form a two-speaker pair when joined with an appositive title by a CJK comma (村人、隊長, #4820).
_JA_COMMA_ROLE_NOUNS = frozenset((
    "町人 旅人 職人 隣人 知人 恋人 証人 犯人 病人 罪人 浪人 通行人 案内人 管理人 料理人 "
    "貴族 女中 番兵 農民 平民 武士 忍者 店員 神官 衛士"
).split())
# と also ties a clause to one noun: 花子と話していた男, 原田と呼ばれた男. A verb stands right before the last noun then.
# 美つ子 is a name.
_JA_CLAUSE_NOUN_RE = lazy_compile(
    "(?![一-龯々][ぁ-ん][子枝江美代]$)[一-龯々][ぁ-ん]*[うくぐすつぬふぶむるただ][一-龯々ァ-ヺー]+$")
# Standalone honorifics (先生/先輩/せんせい/せんぱい/殿) can also head a relative clause: 花子と話していた先生.
_JA_STANDALONE_HONORIFICS = frozenset(("先輩", "せんぱい", "先生", "せんせい", "殿"))
_JA_CLAUSE_VERB_END_RE = lazy_compile(r"[一-龯々][ぁ-ん]*[うくぐすつぬふぶむるただ]$")
_JA_HIRAGANA_NAMES = frozenset("さくら ひなた たろう はなこ じろう みさき あかり あおい ゆき はるか まこと 赤ずきん".split())
_JA_MAX_HIRAGANA_NAME = max(map(len, _JA_HIRAGANA_NAMES))
_JA_HIRAGANA_RA_PLURALS = frozenset(
    "かれら ぼくら おれら わしら きみら おまえら やつら あいつら こいつら そいつら こどもら ひとら おとこら おんなら これら それら あれら".split()
)
_JA_PLURAL_STEMS = tuple(
    "私 僕 俺 彼 彼女 君 人 男 女 子供 子ども 村人 兵士 衛兵 兵 市民 町民 住民 魔物 生徒 学生 仲間 友人 家族 兄弟 姉妹 "
    "老人 若者 少年 少女 騎士 盗賊 使用人 侍女 客 警官 娘 息子 弟子 男子 女子 王子 親 者 奴 我 "
    "悪党 野郎 海賊 敵 賊 鬼 妖怪 獣".split()
)
_CJK_PAIR_ROLES = _JA_SPOKEN_ROLES | frozenset(_JA_PLURAL_STEMS) | _CJK_APPOSITIVE_TITLES | _JA_COMMA_ROLE_NOUNS
# Match whole labels here. 藤原親子 and 金子達 are names.
_CJK_EXACT_GROUP_WORDS = frozenset((
    "皆 众 衆 親子 子達 两个 兩個 甲乙 丙丁 军民 軍民 僧俗 一男一女 父母 爸爸妈妈 爸爸媽媽 师兄弟 師兄弟 双胞胎姐妹 雙胞胎姐妹"
).split())
_ZH_HOUSEHOLD_RE = lazy_compile(r"一家(?:[两兩二三四五六七八九十几幾2-9]|[1-9]\d+)口人?")
_JA_TACHI_WORDS = frozenset({"いたち", "かまいたち", "おいたち", "ついたち"})
_JA_ONE_RELATIVE_RE = lazy_compile(
    "お?(?:[母父](?:親|さん|上)?|親|祖[母父]|乳母|妻|夫|師匠?|主人|隊長)"
)
# A count can govern an adjective and its noun across 的: 两个年轻的士兵.
# A count in a possessor, such as 两位警察, does not count the head noun.
_ZH_COUNTED_ADJECTIVES = frozenset((
    "年轻 年輕 年老 年幼 年长 年長 高大 矮小 受伤 受傷 勇敢 聪明 聰明 美丽 美麗 漂亮 英俊 强壮 強壯 "
    "疲惫 疲憊 疲倦 愤怒 憤怒 陌生 可爱 可愛 著名 善良 忠诚 忠誠 穿制服 穿黑衣 穿白衣 "
    "热心 熱心 普通 幸运 幸運 刚到 剛到 退休 已经退休 已經退休 红头发 紅頭髮 经验丰富 經驗豐富 身着和服 身著和服 "
    "温柔 溫柔 体贴 體貼 温和 溫和 高个子 高個子 长头发 長頭髮 严肃 嚴肅 认真 認真 威猛 沉默 冷酷 "
    "白发 白髮 长须 長鬚 胖胖的 和气 和氣 贪婪 貪婪 狡猾"
).split())
# These nouns name a crowd, but 一名观众 and 女观众 are one person.
_ZH_SINGLE_COUNT_RE = lazy_compile("[一1][个個名位]")
_ZH_CROWD_NOUN_RE = lazy_compile("(?:老百姓|官兵|[群民听聽观觀会會教帮幫][众眾])$")
_ZH_ADJECTIVE_PREFIX_RE = lazy_compile("^(?:很|非常|十分|最|更|比较|比較|特别|特別|刚刚|剛剛)")
_ZH_COLORED_FEATURE_RE = lazy_compile("(?:长着|長著)?[红紅棕褐黄黃黑白蓝藍绿綠灰](?:色)?(?:眼睛|头发|頭髮)")
_ZH_DURATIVE_MODIFIER_RE = lazy_compile(r"[一-龯][着著][一-龯]+")
_ZH_COORDINATED_MODIFIER_RE = lazy_compile(r"(?![一二两兩三四五六七八九十百千几幾][个個名位群队隊班])[一-龯]+")
_ZH_CLOTHING_RE = lazy_compile(r"(?:穿|戴)[一-龯]{0,4}(?:裙|衣|服|帽子|眼镜|眼鏡)")
_CJK_GROUP_SUFFIX_WORDS = tuple((
    "众人 眾人 人群 群众 群眾 大家 大伙儿 大伙 大夥兒 大夥 所有人 全部人 全员 全員 全体 全體 "
    "一家人 全家人 全家 一家子 一家老小 双胞胎 雙胞胎 孪生兄弟 孿生兄弟 孪生姐妹 孿生姐妹 双生子 雙生子 "
    "夫妻 夫妇 夫婦 两口子 兩口子 小两口 老两口 情侣 情侶 兄妹 姐弟 父子 母女 母子 父女 祖孙 祖孫 婆媳 师徒 師徒 主仆 主僕 "
    "俩人 倆人 两人 兩人 二人 三人 四人 五人 六人 七人 八人 九人 十人 数人 數人 几人 幾人 多人 诸人 諸人 群人 "
    "一伙人 一夥人 一群人 一帮人 一幫人 一班人 一队人 一隊人 一行人 一众人 一眾人 "
    "齐声 齊聲 合唱团 合唱團 合唱 合声 合聲 异口同声 異口同聲 诸位 諸位 各位 老百姓 民众 民眾 大众 大眾 "
    "听众 聽眾 观众 觀眾 会众 會眾 教众 教眾 帮众 幫眾 官兵 警卫队 警衛隊 军队 軍隊 部队 部隊 卫队 衛隊 "
    "商队 商隊 船队 船隊 车队 車隊 小队 小隊 队伍 隊伍 团队 團隊 团伙 團夥 陪审团 陪審團 委员会 委員會 议会 議會 警方 "
    "みんな 皆さん みなさん 皆様 みなさま 皆さま 一同 人々 ひとびと 群衆 大衆 観衆 聴衆 観客 連中 一味 一団 一族 家族 一家 両親 騎士団 男女老少 "
    "カップル ペア 双子 ふたご 三つ子 四つ子 斉唱 異口同音 両方 両者 双方 両名 諸君 方々 かたがた "
    "数名 複数人 複数名 複数 大勢 老若男女 男女 ふたり さんにん よにん 二名 三名 四名 五名 二人組 三人組 四人組"
).split())
_CJK_COUNT_CLASSIFIER_PREFIX_RE = lazy_compile(
    r"^(?:(?:两|兩|二|三|四|五|六|七|八|九|十|百|千|万|萬|几|幾|数|數|多|[2-9]|[1-9]\d+)(?:个|個|名|位(?!尼|中将|少将|局|殿|入道))"
    r"|(?:一群|一伙|一夥|一帮|一幫|一[队隊班](?!副?[队隊班]?(?:[长長]|主任)|老[师師]$|[队隊][员員]$)"
    r"|一众|一眾|[一这這那][对對](?!一|[门門])|全体|全體|所有(?!者)|全部|各位|诸位|諸位|複数|大勢|多数))"
    r"(?=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff])"
)
_CJK_DIGIT_OR_PAIR_PREFIX_RE = lazy_compile(
    r"^(?:(?:[2-9]|[1-9]\d+)(?:[人名](?!目|[队隊][长長])|人組|兄弟|姐妹|姊妹|姉妹)"
    r"|(?:两|兩|二|三|四|五|六|七|八|九|十|几|幾|数|數|多)(?:兄弟|姐妹|姊妹|姉妹|兄妹|姐弟|父子|母女|母子|父女|夫妻|夫妇|夫婦|双胞胎|雙胞胎))"
)
_CJK_LIANG_PREFIX_RE = lazy_compile("^[两兩][人男女老少村民士兵侍卫衛护護强強盗盜贼賊孩丫和道仆僕商官将將僧姐妹兄弟]")   # Not 两广总督.
_CJK_ZHONG_PREFIX_RE = lazy_compile(
    r"^[众眾诸諸](?:人|将|將|兵|僧|官|大?臣|贼|賊|匪|徒|弟子|村民|宾客|賓客|护卫|護衛|侍卫|侍衛|卫兵|衛兵|士兵|丫鬟|位|兄弟|姐妹|长老|長老|百姓|乡亲|鄉親)"
)
_JA_PLURAL_NO_PREFIXES = frozenset(
    "二人 三人 四人 五人 六人 七人 八人 九人 十人 数人 何人 ふたり さんにん よにん 二名 三名 四名 五名 数名 複数 大勢 多く すべて 全て 多数".split()
)
_JA_DIGIT_NO_PREFIX_RE = lazy_compile(r"^(?:[2-9]|[1-9]\d+)[人名]$")

_EU_WORD_RE = lazy_compile(r"[^\W\d_]+|\d+")
_COORDINATION_DEGREE_WORDS = {
    "et": frozenset("tres assez plus moins fort".split()),
    "und": frozenset("etwas leicht sehr besonders ziemlich".split()),
    "и": frozenset("очень крайне весьма довольно немного".split()),
}
_EU_CONJUNCTIONS = frozenset(_COORDINATION_DEGREE_WORDS)
_FR_APPOSITIVE_OCCUPATIONS = frozenset((
    "acteur architecte artisan auteur boucher charpentier cuisinier dramaturge ecrivain historien musicien peintre poete sculpteur"
).split())
_FR_SINGULAR_DETERMINERS = frozenset("le la l un une ce cet cette".split())
_FR_PERSON_STARTS = frozenset((
    "mon ma ton ta son sa notre votre leur lui elle eux elles moi toi nous vous celui celle "
    "frere soeur pere mere fils fille roi reine prince princesse acteur actrice danseur danseuse"
).split())
# Cast labels arrive in capitals, so case alone cannot tell two names from two adjectives.
_FR_PERSON_NAMES = frozenset((
    "andre jose rene jean paul pierre jacques louis bernard rose marie anne louise jeanne francoise dupont durant durand martin"
).split())
# A pair of adjectives beside one of these nouns describes that person, also without an article: HOMME GRAND ET MINCE.
_FR_PERSON_NOUNS = frozenset((
    "homme femme garcon fille fillette vieillard enfant dame demoiselle officier soldat policier serveur serveuse servante "
    "marin matelot paysan paysanne etudiant etudiante medecin moine pretre"
).split())
_DE_PERSON_NOUNS = frozenset((
    "mann frau junge madchen kind herr dame greis greisin knabe bursche ritter reiter konig konigin wirt wirtin bauer "
    "bauerin soldat magd diener dienerin fremder bettler hexe zwerg wachter koch kochin lehrer lehrerin handler polizist "
    "arzt arztin nachbar nachbarin matrose kellner kellnerin"
).split())
_RU_ADJECTIVE_PREFIXES = _COORDINATION_DEGREE_WORDS["и"] | frozenset((
    "один одна этот эта тот та мой моя твой твоя наш наша ваш ваша некий некая самый самая самое наиболее"
).split())
# These end like an adjective or like the case after В and С.
_RU_NAMES_IN_Y = frozenset((
    "сергей андрей алексей николай дмитрий юрий василий григорий евгений аркадий георгий анатолий валерий виталий матвей тимофей"
).split())
# What follows one of these belongs to the person before it: DER MANN MIT HUT UND MANTEL.
_EU_ATTRIBUTE_PREPOSITIONS = frozenset("mit in im ohne fur en avec sans a au aux dans sous pour в во с со без".split())
_EU_RELATION_NOUNS = frozenset((
    "sohn tochter mutter vater bruder schwester enkel enkelin neffe nichte onkel tante witwe freund freundin huter "
    "fils fille mere pere frere soeur oncle tante cousin cousine epouse neveu niece veuve ami amie "
    "hijo hija madre padre hermano hermana tio tia abuelo abuela primo prima nieto nieta sobrino sobrina viuda amigo amiga "
    "figlio figlia fratello sorella nonno nonna zio zia cugino cugina nipote moglie marito amico amica "
    "filho filha mae pai irmao irma avo sobrinho sobrinha esposa esposo viuva"
).split())
_DE_KIN_ENDINGS = ("sohn", "tochter", "mutter", "vater", "bruder", "schwester", "enkel", "enkelin", "neffe", "nichte", "onkel", "tante")
_DE_FAMILY_NAMES = frozenset("muller meyer meier schmidt schmitt schneider schulz schultz fischer weber wagner becker hoffmann".split())
_DE_PERSON_NAMES = _DE_FAMILY_NAMES | frozenset("hans grete peter karl klaus otto max anna fritz heinz werner helga".split())
_DE_ORDINAL_STEMS = ("erst", "zweit", "dritt", "viert", "funft", "sechst", "siebt", "acht", "neunt", "zehnt")
_RU_ADJECTIVE_ENDINGS = (("ый", "ий", "ой"), ("ая", "яя"), ("ое", "ее"))
_RU_ORDINAL_RE = lazy_compile("(?:перв|втор|трет|четв[её]рт|пят|шест|седьм|восьм|девят|десят)(?:ый|ой|ий|ая|яя|ое|ее)")
# These pairs describe two people: СТАРШИЙ И МЛАДШИЙ БРАТ, DIE KLEINE UND GROSSE SCHWESTER.
_EU_CONTRASTING_STEMS = (("старш", "младш"), ("стар", "молод"), ("лев", "прав"), ("высок", "низк"), ("толст", "тонк"), ("умн", "глуп"),
                         ("klein", "gro"), ("alt", "jung"), ("petit", "grand"), ("vieux", "jeune"), ("vieille", "jeune"),
                         ("bon", "mechant"), ("gentil", "mechant"))
_DE_NOBLE_TITLES = frozenset("furst furstin graf grafin herzog herzogin konig konigin prinz prinzessin".split())
_EU_PERSONAL_TITLES = frozenset((
    "mr mrs miss ms dr sir lady lord prof rev capt col gen sgt lt monsieur mme madame mlle mademoiselle madam herr frau fraulein fraeulein "
    "senor senora senorita sr sra srta don dona signor signora signorina senhor senhora senhorita "
    "господин госпожа мистер миссис доктор профессор"
).split())
# Italian/Portuguese/Spanish "e" pairs: require an IT/PT/ES article, title, or given name (avoiding English surnames
# and Spanish compound family names like "Eduardo Dato e Iradier" or "Robert E Lee").
_IT_PT_ES_E_PERSON_STARTS = frozenset((
    "il lo la i gli le un uno una o a os as um uma el los las "
    "suo sua suoi sue mio mia meu minha seu sua mi su "
    "signor signora signorina senhor senhora senhorita senor senora senorita sr sra srta don dona dom "
    "dottor dottore dottoressa doutor doutora padre madre frate suor fra sor fray "
    "marco lucia paolo francesca giuseppe giovanni antonio luigi pietro francesco matteo lorenzo alessandro "
    "andrea stefano davide federico riccardo roberto michele nicola simone filippo carlo enrico sergio "
    "mario luca renzo dante romeo giulietta fabio tommaso gianni leonardo gabriele giacomo alberto vincenzo "
    "salvatore domenico massimo cesare giulio emanuele daniele alessio guido aldo enzo claudio emilio "
    "paola elena sara giulia chiara anna maria laura silvia alessia valentina federica beatrice martina "
    "sofia aurora alice greta bianca elettra caterina margherita elisabetta teresa claudia "
    "joao pedro jose carlos paulo rafael miguel tiago diogo bruno gustavo felipe henrique eduardo "
    "guilherme rodrigo fernando marcelo andre bernardo gabriel manuel afonso lucas mateus thiago caio artur raul "
    "ana ines mariana carolina matilde leonor catarina clara rita joana "
    "helena isabel luisa luiza juliana camila amanda gabriela fernanda patricia leticia vitoria "
    "irene ignacio ivan isidro ismael imelda irma ildefonso inigo isidora hipolito hilario"
).split())
_IT_PT_ES_E_SURNAME_PARTICLE_ARTICLES = frozenset({"la", "le", "lo", "el", "o", "a", "i"})
# Only Italian/Portuguese determiners can follow "e" (Spanish uses "y" before los/las/mi/su, never "e").
_IT_PT_ES_E_UNAMBIGUOUS_DETERMINERS = frozenset((
    "il un uno una gli os as um uma "
    "suo sua suoi sue mio mia meu minha seu"
).split())
_IT_PT_ES_E_TITLES = frozenset((
    "signor signora signorina senhor senhora senhorita senor senora senorita "
    "dottor dottore dottoressa doutor doutora padre madre frate suor fray"
).split())
_EN_MIDDLE_INITIAL_TITLES = frozenset("mr mrs miss ms dr sir lady lord prof rev capt col gen sgt lt".split())
_IT_PT_ES_E_UNAMBIGUOUS_RIGHT_NAMES = frozenset((
    "luigi lucia giulia giuseppe giovanni francesco francesca matteo lorenzo alessandro "
    "paolo paola pietro stefano davide federico federica riccardo roberto michele nicola "
    "filippo enrico chiara alessia valentina martina caterina margherita elisabetta giulietta "
    "joao pedro jose paulo tiago diogo gustavo felipe henrique eduardo guilherme rodrigo "
    "marcelo bernardo afonso ines mariana matilde leonor catarina joana leticia vitoria "
    "ignacio isidro ismael imelda ildefonso inigo isidora hipolito hilario"
).split())
_IT_PT_ES_SINGULAR_DETERMINERS = frozenset("il lo la l un uno una o a um uma el".split())
_IT_PT_ES_E_PAIR_NOUNS = _EU_RELATION_NOUNS | frozenset((
    "uomo donna ragazzo ragazza bambino bambina re regina principe principessa "
    "homem mulher rapaz moca menino menina rei rainha "
    "hombre mujer chico chica nino nina rey reina"
).split())
# Y joins two family names of one person too: ORTEGA Y GASSET. So an article, a title or a first name must follow.
_ES_PERSON_STARTS = frozenset((
    "el la los las un una su sus mi don dona senor senora senorita fray sor maria jose juan luis carlos ana pedro pablo "
    "miguel antonio francisco manuel javier diego jorge fernando rafael andres alberto alejandro ramiro sancho lola "
    "ines isabel carmen elena lucia marta laura rosa teresa julia clara sofia pilar dolores mercedes paula sara eva "
    "beatriz catalina blanca luisa juana josefa ignacio enrique ricardo roberto felipe tomas vicente joaquin"
).split())
# A plural noun ends the label of a group if the label has only that noun or starts with one of these words. So JOHN DONNE,
# HANS VOLK and ОТЕЦ ДЕВОЧКИ are one person each.
_EU_LEADING_WORDS = frozenset((
    "le la l les un une ce cet cette ces mes tes ses nos vos leurs der die das den dem ein eine el los las una unos unas "
    "sus mis tus il lo i gli uno o a os as um uma uns umas meus minhas seus suas meine deine seine ihre unsere eure "
    "мои твои его ее их наши ваши свои эти те"
).split())
# JURI, GIOVANI, CASAL, VECCHI and Italian plural-noun surnames alone are names of people.
# With an article, GLI ANZIANI, O CASAL, I VICINI, I CITTADINI, IL CONSIGLIO and I MONACI stay groups (#4820).
_EU_BARE_NAMES = frozenset((
    "amis donne jurado pareja coro volk kinder heere jungen damen bande gens conseil menge "
    "juri casal giovani vecchi preti cavalieri bando amici vicini cittadini consiglio monaci"
).split())
_EU_PREPOSITIONS = frozenset((
    "d di da do della dello dell de du des a au aux dans en avec sur sous par pour chez entre sans del con sin por para al sobre bajo "
    "desde hacia nel nella dei degli delle dos das no na com sem "
    "von vom in im aus mit bei beim zu zum zur auf an am fur uber unter vor hinter neben zwischen durch ohne "
    "из в во на с со у от к ко о об при для без под над перед за между среди через"
).split())
_DE_GENITIVE_STARTS = frozenset("der einer meiner deiner seiner ihrer unserer eurer".split())   # DER ANFÜHRER EINER BANDE
_EU_PARTITIVE_PREPOSITIONS = _DE_GENITIVE_STARTS | {"de", "des", "von", "из"}
_EU_PARTITIVE_QUANTIFIERS = frozenset((
    "deux trois quatre cinq sept huit neuf dix plusieurs quelques tous toutes "
    "zwei drei vier funf sechs sieben acht neun zehn alle beide einige mehrere viele "
    "dos tres cuatro cinco siete ocho nueve diez varios varias algunos algunas muchos muchas todos todas ambos ambas "
    "два две три четыре пять двое трое четверо пятеро оба обе все несколько многие"
).split())
_EU_EXACT_PHRASES = frozenset({
    ("tout", "le", "monde"), ("la", "police"), ("le", "couple"), ("le", "jury"),
    ("la", "policia"), ("a", "policia"), ("la", "polizia"),
    ("das", "paar"), ("ein", "paar"), ("das", "team"), ("die", "jury"),
})
_EU_COLLECTIVE_OR_PLURAL_HEADS = frozenset((
    # French
    "foule foules choeur choeurs chœur chœurs groupe groupes famille familles paire paires quatuor "
    "jumeaux jumelles triples tous toutes ensemble unisson peuple gens bande troupe troupes equipage equipe "
    "assemblee conseil comite clerge armee gardes soldats hommes femmes enfants freres soeurs sœurs "
    "garcons filles amis amies voisins voisines serviteurs domestiques marins eleves etudiants citoyens "
    "passants invites prisonniers temoins spectateurs auditeurs ouvriers officiers pretres paysans "
    # German (umlauts preserved, plus ASCII ae/oe/ue variants)
    "menge menschenmenge chor gruppe gruppen familie familien ehepaar quartett zwillinge drillinge vierlinge "
    "alle beide zusammen gemeinsam einstimmig leute volk truppe truppen mannschaft besatzung komitee "
    "ausschuss gericht publikum versammlung gemeinde klerus polizei armee gefolge schar meute sippe haushalt "
    "geschwister eltern großeltern grosseltern soldaten wachen männer maenner frauen kinder menschen herren "
    "damen jungen jungs brüder brueder schwestern mütter muetter väter vaeter söhne soehne töchter toechter "
    "freunde freundinnen nachbarn nachbarinnen fremden offiziere matrosen studenten mitglieder passagiere "
    "gefangenen zeugen banditen stimmen bauern knechte heere kameraden kollegen kunden patienten kaufleute "
    "landleute gäste gaeste mägde maegde ältesten aeltesten übrigen uebrigen gefährten gefaehrten anderen "
    # Spanish / Italian / Portuguese
    "multitud muchedumbre gentio coro grupo familia pareja gemelos gemelas mellizos mellizas todos todas "
    "juntos juntas ambos ambas unisono gente pandilla tropa tropas tripulacion equipo consejo jurado asamblea "
    "clero soldados guardias hombres mujeres ninos ninas chicos chicas padres hermanos hermanas hijos hijas "
    "amigos amigas vecinos vecinas aldeanos aldeanas ciudadanos sirvientes criados criadas marineros "
    "estudiantes prisioneros testigos invitados visitantes bandidos sacerdotes oficiales voces ancianos jovenes "
    "otros otras folla gruppo gemelli gemelle guardie soldati uomini donne bambini bambine tutti tutte insieme "
    "entrambi entrambe abitanti cittadini paesani villici contadini ragazzi ragazze giovani anziani vecchi "
    "signori fratelli sorelle genitori figli figlie amici amiche vicini vicine servi serve domestici domestiche "
    "marinai studenti studentesse prigionieri testimoni ospiti visitatori banditi ladri sacerdoti preti monaci "
    "ufficiali cavalieri voci altri altre compagni compagne operai mercanti viaggiatori passeggeri spettatori "
    "ascoltatori popolani famiglia coppia squadra esercito giuria assemblea consiglio equipaggio "
    "multidao guardas homens mulheres criancas gemeos gemeas aldeoes aldeas habitantes cidadaos vizinhos vizinhas "
    "irmaos irmas filhos filhas servos servas camponeses camponesas marinheiros marinheiras prisioneiros prisioneiras "
    "testemunhas convidados convidadas ladroes oficiais vozes outros outras viajantes rapazes mocas meninos meninas "
    "jovens velhos anciaos senhores senhoras turba casal equipa equipe tripulacao bando gangue juri "
    "conselho assembleia exercito "
    # Russian (Cyrillic, ё folded to е)
    "толпа толпы хор группа группы семья семейство пара парочка дуэт трио квартет близнецы двойняшки тройняшки "
    "все оба обе вместе хором унисон народ люди публика аудитория зрители слушатели банда шайка отряд команда "
    "экипаж войско войска армия полиция стража охрана совет комитет суд присяжные собрание духовенство прислуга "
    "челядь родня родственники родители супруги двое трое четверо пятеро шестеро семеро несколько многие "
    "остальные прочие другие голоса солдаты стражники охранники часовые мужчины женщины дети ребята мальчики "
    "девочки девушки юноши братья сестры сыновья дочери друзья подруги соседи жители крестьяне сельчане "
    "горожане граждане слуги горничные рабочие работники офицеры матросы моряки ученики студенты гости "
    "посетители незнакомцы путники пассажиры пленники узники свидетели прохожие очевидцы разбойники бандиты "
    "священники монахи старики старухи старейшины воины рыцари господа дамы мужики бабы члены"
).split())
_DE_PLURAL_DETERMINERS = frozenset((
    "die alle beide einige mehrere viele wenige diese jene unsere eure ihre seine meine "
    "zwei drei vier fünf funf sechs sieben acht neun zehn"
).split())
_DE_ZERO_PLURAL_NOUNS = frozenset((
    "wächter waechter mädchen maedchen besucher diener arbeiter schüler schueler dorfbewohner stadtbewohner "
    "bewohner bürger buerger sprecher zuschauer zuhörer zuhoerer priester räuber raeuber ritter lehrer "
    "sänger saenger tänzer taenzer jäger jaeger fischer händler haendler künstler kuenstler wanderer "
    "reisenden angestellten verwandten bekannten alten"
).split())
_FR_PLURAL_DETERMINERS = frozenset(
    "les plusieurs quelques tous toutes deux trois quatre cinq sept huit neuf dix".split()
)
_FR_EXTRA_PLURAL_HEADS = frozenset((
    "villageois bourgeois voix autres anciens jeunes vieux pauvres riches morts "
    "deux trois quatre cinq six sept huit neuf dix "
    "voyageurs chasseurs pecheurs moines chevaliers seigneurs dames messieurs bandits parents"
).split())
_FR_EXCLUDED_S_WORDS = frozenset((
    "jones adams charles james giles miles jules thomas davis lewis harris williams evans rogers brooks "
    "collins edwards hughes sanders myers ross bates hayes corps news series species lens paris louis denis "
    "mars alexis boris morris curtis travis ellis willis francis frances agnes moses jacques georges hans lars "
    "niels jens anders"
).split())
_ES_PLURAL_DETERMINERS = frozenset((
    "los las estos estas esos esas aquellos aquellas varios varias algunos algunas muchos muchas "
    "pocos pocas todos todas ambos ambas dos tres cuatro cinco seis siete ocho nueve diez"
).split())
_ES_NAME_TAILS = frozenset("santos passos reis anjos ramos casas vegas palmas heras angeles rios arcos".split())   # DOS PASSOS
_FR_PLURAL_ENDINGS = ("eurs", "iers", "iens", "istes", "euses", "ieres", "iennes")     # LES and DIX are first names too: LES ROBERTS.
_ES_EXTRA_PLURAL_HEADS = frozenset("dos tres cuatro cinco seis siete ocho nueve diez".split())
# Omit "otto" (eight) because it is a first name: DER SOHN VON ANNA UND OTTO. Omit "le" here because French "Le Comte" is singular; Italian "le <plural>" uses _EU_COLLECTIVE_OR_PLURAL_HEADS.
_IT_PLURAL_DETERMINERS = frozenset((
    "i gli questi queste quei quegli quelle alcuni alcune molti molte parecchi parecchie vari varie "
    "pochi poche tutti tutte entrambi entrambe due tre quattro cinque sei sette nove dieci"
).split())
_PT_PLURAL_DETERMINERS = frozenset((
    "os as estes estas esses essas aqueles aquelas varios varias alguns algumas muitos muitas "
    "poucos poucas todos todas ambos ambas dois duas tres quatro cinco seis sete oito nove dez"
).split())
_RU_PLURAL_DETERMINERS = frozenset(
    "два две три четыре пять шесть семь восемь девять десять двое трое четверо пятеро оба обе все несколько многие эти те".split()
)
_EU_GROUP_STARTS = (_EU_LEADING_WORDS | _DE_PLURAL_DETERMINERS | _FR_PLURAL_DETERMINERS
                    | _ES_PLURAL_DETERMINERS | _IT_PLURAL_DETERMINERS | _PT_PLURAL_DETERMINERS
                    | _RU_PLURAL_DETERMINERS)
# Left-hand starts for IT/PT/ES "e" pairs so English bare middle initial E (JOHN E GABRIEL, ROBERT E LA FOLLETTE) stays one person (#4820).
_IT_PT_ES_E_LEFT_STARTS = (
    _IT_PT_ES_E_PERSON_STARTS | _ES_PERSON_STARTS | _IT_PT_ES_SINGULAR_DETERMINERS
    | _IT_PT_ES_E_PAIR_NOUNS | _IT_PLURAL_DETERMINERS | _PT_PLURAL_DETERMINERS | _ES_PLURAL_DETERMINERS
)


def _get_ja_honorific_ending(text, end=None, start=0):
    """Return the Japanese honorific suffix in ``text[start:end]`` when a valid stem precedes it."""
    stop = len(text) if end is None else end
    for ending in _JA_HONORIFIC_ENDINGS:
        # Two-character compounds ending in 殿 (神殿, 宮殿, 御殿, 高殿) are buildings or surnames, not -dono.
        min_stem = 2 if ending == "殿" else 1
        if stop - start >= len(ending) + min_stem and text.endswith(ending, start, stop):
            return ending
    return ""


def _get_dot_speaker_kind(part):
    """Require the same kind of speaker on both sides of an ambiguous dot."""
    honorific = _get_ja_honorific_ending(part)
    if honorific:
        # お母さん・花子さん is a role and a name; 王 takes 様/さま as a king (王様) and other honorifics as a surname (王先生).
        stem = part.removesuffix(honorific).removeprefix("お")
        if stem in _JA_SPOKEN_ROLES and not (stem == "王" and honorific not in ("様", "さま")):
            return "role"
        return "marked"
    if part in _CJK_DOT_JOBS:
        return "job"
    if part in _CJK_DOT_ROLES:
        return "role"
    if part in _JA_STANDALONE_SURNAMES:
        return "surname"
    if _INDEXED_SPEAKER_RE.fullmatch(part):
        return "marked"
    if (part in _JA_HIRAGANA_NAMES or part in ("直人", "和人", "美咲")
            or _JA_PERSON_NAME_RE.fullmatch(part) or _JA_FULL_NAME_RE.fullmatch(part)):
        return "name"
    if not _ZH_PERSON_NOUN_RE.fullmatch(part) and (_ZH_FULL_NAME_RE.fullmatch(part) or _ZH_SHORT_NAME_RE.fullmatch(part)):
        return "name"
    if part.isascii() and part.isalpha():
        return "latin"
    return None


def _is_zh_modifier_list(modifier):
    # 优雅、高贵 describes one person. A person before 的, as in 张三、李四的妻子,
    # is evidence of a list of people instead.
    modifier = _CJK_COUNT_CLASSIFIER_PREFIX_RE.sub("", _ZH_SINGLE_COUNT_RE.sub("", modifier.strip()))
    items = (item.strip().removesuffix("的") for item in modifier.split("、"))
    return not any("的" in item or (item[-2:] not in _ZH_PERSON_LIKE_ADJECTIVES
                                   and (_get_dot_speaker_kind(item) or _ZH_LISTED_PERSON_RE.search(item)))
                   for item in items)


def _is_cjk_modifier_list(text):
    left, separator, right = text.rpartition("的")
    if separator and right and "、" not in right:
        return _is_zh_modifier_list(left)
    if re.fullmatch("(?:院|校|系)[长長]、教授[一-龯]{2,4}", text):
        return True
    parts = [part.strip() for part in text.split("、")]
    # Repeated mimetic words describe the noun after の. Its own count still applies.
    modifier, _, noun = parts[-1].partition("の")
    if (noun and _JA_REPEATED_MODIFIER_RE.fullmatch(modifier)
            and all(_JA_REPEATED_MODIFIER_RE.fullmatch(part) for part in parts[:-1])):
        return True
    return (all(part in _JA_NA_ADJECTIVES or _JA_LISTED_MODIFIER_RE.fullmatch(part) and not _get_dot_speaker_kind(part)
                for part in parts[:-1])
            and bool(re.fullmatch("[一-龯々ぁ-んァ-ヺー]+[いたなのるう][一-龯々ァ-ヺー]+[ぁ-ん]*", parts[-1])))


def _is_ko_singular_deul_name(word):
    """True for singular Korean words and personal names ending in 들 (김산들, 강버들, 실버들; #4820)."""
    if word in _KO_SINGULAR_DEUL_WORDS or word in _KO_SINGULAR_DEUL_COMPOUNDS:
        return True
    if word in _KO_PLURAL_DEUL_EXCEPTIONS:
        return False
    if len(word) == 3 and word[0] in _KO_SURNAMES and word[1:] in _KO_SINGULAR_DEUL_GIVEN_NAMES:
        return True
    return len(word) == 4 and word[:2] in _KO_COMPOUND_SURNAMES and word[2:] in _KO_SINGULAR_DEUL_GIVEN_NAMES


def _is_ko_job_or_role(part):
    """True for a Korean title, occupation, or role noun rather than a personal name (#4820)."""
    if not part or _is_korean_group_speaker_label(part):
        return False
    return part in _CJK_APPOSITIVE_TITLES or part in _KO_JOB_OR_ROLE_NOUNS or part.endswith(_KO_JOB_ENDINGS)


def _is_cjk_name_and_title_pair(parts):
    """True for a single person followed (or preceded) by a bare appositive title, such as 太郎、隊長 or 张三，队长 (#4219)."""
    if len(parts) != 2:
        return False
    left, right = parts
    if _CJK_EPITHET_PREFIX_RE.match(right):
        return True
    left_is_title = left in _CJK_APPOSITIVE_TITLES
    right_is_title = right in _CJK_APPOSITIVE_TITLES
    if left_is_title == right_is_title:
        return False
    other = right if left_is_title else left
    # Keep role + title pairs (e.g. 老師、校長, 村人、隊長, 병사, 대장, 농부, 대장) as two people; only single-person names stay unblocked (#4820).
    if other in _CJK_PAIR_ROLES:
        return False
    kind = _get_dot_speaker_kind(other)
    if kind in ("role", "job"):
        return False
    if kind in ("name", "surname", "marked"):
        return True
    # Hangul personal names (2-4 syllables) or rare CJK 2-4 char names not listed as roles.
    if (_HAS_HANGUL_RE.search(other) and not _is_korean_group_speaker_label(other)
            and not _is_ko_job_or_role(other) and other not in _KO_PERSON_ROLE_NOUNS):
        return True
    return bool(re.fullmatch(r"[\u4e00-\u9fff]{2,4}", other)
                and not _ZH_PERSON_NOUN_RE.fullmatch(other) and not _ZH_LISTED_PERSON_RE.search(other))


def _is_cjk_speaker_list(parts):
    """True if all ``parts`` of a label with commas are names, or all are roles (#4219).

    张三，李四 and 国王，王后 are two people. A comma also ties one person to a job or a description, and no list has all of
    those: 诸葛亮，丞相, 张三，铁匠 and 김철수, 대장장이. So a part that is neither a known name nor a known role leaves one person.
    """
    if any(_HAS_HANGUL_RE.search(part) for part in parts):
        if _is_cjk_name_and_title_pair(parts):
            return False
        if any(part in _KO_PERSON_ROLE_NOUNS for part in parts):
            return True
        # 마을 대장장이, 조선의 장군, and Korean jobs/roles describe the person whose name is next to them (#4820).
        described = [" " in part or "의" in part[1:-1] or _is_ko_job_or_role(part) for part in parts]
        return sum(not item for item in described) != 1
    kinds = ["role" if part in _CJK_PAIR_ROLES or kind in ("role", "job") else "name" if kind else None
             for part in parts for kind in (_get_dot_speaker_kind(part),)]
    return None not in kinds and len(set(kinds)) == 1


def has_group_speaker_separator(name):
    """True if ``name`` contains an explicit multi-speaker separator (#3588, #4219).

    Recognizes ASCII (``/``, ``&``, ``+``), fullwidth (``／``, ``＆``, ``＋``),
    and CJK enumeration/comma separators (``、``, ``，``, ``,``, ``・``, ``･``).
    Keeps foreign names joined with ``・`` (``ノラ・ベルク``, ``ジョン・H・ワトソン``),
    Latin comma formats (``Smith, Jr.``, ``Puriņa, Sintija``), and CJK name+title
    appositives (``太郎、隊長``, ``张三，队长``) unblocked.
    """
    text = unicodedata.normalize("NFC", remove_silent_word_characters(str(name or ""))).strip()
    if not text:
        return False
    if any(sep in text for sep in _GROUP_ALWAYS_SEPARATORS):
        return True
    if "、" in text:
        parts = [part.strip() for part in text.split("、")]
        if all(parts) and _is_cjk_name_and_title_pair(parts):
            return False
        if not _is_cjk_modifier_list(text):
            return True
    if _CJK_COMMA_RE.search(text):
        parts = [part.strip() for part in _CJK_COMMA_RE.split(text)]
        if (len(parts) >= 2 and all(parts)
                and all(_HAS_CJK_KANA_OR_HANGUL_RE.search(part) for part in parts)
                and not _is_cjk_modifier_list("、".join(parts))
                and _is_cjk_speaker_list(parts)):
            return True
    parts = [part.strip() for part in _MIDDLE_DOT_RE.split(text)]
    if len(parts) < 2:
        return False
    if all(part in _ZH_DOT_SURNAMES for part in parts):
        return True
    if any(
        _FOREIGN_NAME_PART_RE.search(part)
        and part not in _CJK_DOT_ROLES
        and not _get_ja_honorific_ending(part)
        and not _JA_FULL_NAME_RE.fullmatch(part)
        for part in parts
    ):
        return False
    if all(_HAN_NAME_PART_RE.fullmatch(part) for part in parts):
        if any(len(_ZH_TRANSCRIPTION_SYLLABLES.intersection(part)) >= 2
               and not _ZH_FULL_NAME_RE.fullmatch(part) for part in parts):
            return False
    kind = _get_dot_speaker_kind(parts[0])
    return kind is not None and all(_get_dot_speaker_kind(part) == kind for part in parts[1:])


def _is_cjk_or_katakana_or_alnum(char):
    code = ord(char)
    return (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF
            or 0x30A1 <= code <= 0x30FA or code == 0x30FC
            or (code < 0x3040 and char.isalnum()))


def _has_cjk_top_level_conjunction(text):
    # Only inspect the neighbors of each conjunction. A long label can contain many of them.
    first_owner = max(text.find("的"), text.find("の"))
    person_noun = _ZH_PERSON_END_RE.search(text)
    honorific = _get_ja_honorific_ending(text)
    clause_text = text.removesuffix(honorific) if honorific else text
    clause = _JA_CLAUSE_NOUN_RE.search(clause_text)
    if clause is None and honorific in _JA_STANDALONE_HONORIFICS:
        clause = _JA_CLAUSE_VERB_END_RE.search(clause_text)
    for match in _CJK_CONJUNCTION_RE.finditer(text):
        conj = match.group(0)
        start, end = match.span()
        if not start or end == len(text) or start < first_owner:
            continue
        spaced = text[start - 1].isspace() and text[end].isspace()
        if conj in ("以及", "および", "及び", "ならびに", "並びに") or (spaced and conj != "と"):
            return True
        left, right = start, end
        while left and text[left - 1].isspace():
            left -= 1
        while right < len(text) and text[right].isspace():
            right += 1
        if conj == "と":
            if clause and right <= clause.start():
                continue
            if spaced:
                return True
            if (_get_ja_honorific_ending(text, left)
                    and _get_ja_honorific_ending(text, start=right)):
                return True
            # An internal と is common in one name. Require a known name on each hiragana side.
            left_name = left <= _JA_MAX_HIRAGANA_NAME and text[:left] in _JA_HIRAGANA_NAMES
            right_name = len(text) - right <= _JA_MAX_HIRAGANA_NAME and text[right:] in _JA_HIRAGANA_NAMES
            if ((left_name or _is_cjk_or_katakana_or_alnum(text[left - 1]))
                    and (right_name or _is_cjk_or_katakana_or_alnum(text[right]))):
                return True
        elif left == 1 and right == len(text) - 1:
            if text[0] in _CJK_PAIR_ATOMS and text[-1] in _CJK_PAIR_ATOMS:
                return True
            if conj in ("与", "與") and _ZH_PERSON_START_RE.match(text) and _ZH_PERSON_START_RE.match(text, right):
                return True
        elif (left >= 2 and len(text) - right >= 2
              and not _ZH_WORD_WITH_CONJUNCTION_RE.match(text, start)
              and (_ZH_PERSON_START_RE.match(text, right) or (conj != "及" and person_noun))):
            return True
    return False


def _is_zh_description(modifier):
    if "、" in modifier:
        return _is_zh_modifier_list(modifier)
    if modifier.startswith("又"):
        # 又高又瘦 describes one subject. 又一位 introduces another count.
        terms = modifier[1:].split("又")
        return len(terms) >= 2 and all(_ZH_COORDINATED_MODIFIER_RE.fullmatch(term) for term in terms)
    words = [_ZH_ADJECTIVE_PREFIX_RE.sub("", word.strip()) for word in re.split("而且|而|且|又", modifier)]
    return all(word in _ZH_COUNTED_ADJECTIVES or _ZH_COLORED_FEATURE_RE.fullmatch(word)
               or _ZH_DURATIVE_MODIFIER_RE.fullmatch(word) or _ZH_CLOTHING_RE.fullmatch(word) for word in words)


def _has_counted_zh_modifier(prefix, count_pattern=_CJK_COUNT_CLASSIFIER_PREFIX_RE):
    """Follow adjectives back to their count. Stop at the first possible owner."""
    for modifier in reversed(prefix.split("的")):
        modifier = modifier.strip()
        count = count_pattern.match(modifier)
        if count:
            modifier = modifier[count.end():]
        if not _is_zh_description(modifier):
            return False
        if count:
            return True
    return False


def _is_cjk_group_speaker_label(text):
    text = text.rstrip("。．.!！?？")
    if _MULTILINGUAL_PAREN_TAG_RE.search(text.upper()):
        return True
    if _has_cjk_top_level_conjunction(text):
        return True
    head = text
    if "的" in head:
        left, right = head.rsplit("的", 1)
        left, right = left.strip(), right.strip()
        if right:
            if _has_counted_zh_modifier(left):
                return True
            if _ZH_CROWD_NOUN_RE.fullmatch(right) and _has_counted_zh_modifier(left, _ZH_SINGLE_COUNT_RE):
                return False
            head = right
    if "之" in head[1:-1]:
        head = head.rsplit("之", 1)[1]
    if "の" in head:
        left, right = head.split("の", 1) if "、" in head else head.rsplit("の", 1)
        left, right = left.strip(), right.strip()
        if left and right:
            role, separator, name = right.removesuffix("です").partition("である")
            # In 二人の娘である花子 the count belongs to the description.
            # Still check the named subject for its own plural markers.
            if role and name:
                head = name
            elif ((left in _JA_PLURAL_NO_PREFIXES or _JA_DIGIT_NO_PREFIX_RE.match(left))
                  and "を" not in right  # 三人の子を持つ母
                  and not (not separator and _JA_ONE_RELATIVE_RE.fullmatch(role))
                  and not _JA_EXPLICIT_SINGLE_COUNT_RE.search(right)):
                return True
            else:
                head = right
    if not head:
        return False
    if head in _CJK_EXACT_GROUP_WORDS or _ZH_HOUSEHOLD_RE.fullmatch(head):
        return True
    if head in ("哥们", "哥們", "爷们", "爺們", "纯爷们", "純爺們", "老娘们", "老娘們", "书法大家", "書法大家"):
        return False
    if len(head) >= 2 and head[-1] in ("们", "們", "俩", "倆") and _is_cjk_or_katakana_or_alnum(head[-2]):
        return True
    if len(head) >= 3 and head.endswith("たち") and head not in _JA_TACHI_WORDS:
        return True
    if len(head) >= 2 and head.endswith("ら"):
        if head in _JA_HIRAGANA_RA_PLURALS:
            return True
        if head != "自ら" and (0x4E00 <= ord(head[-2]) <= 0x9FFF
                             or 0x30A1 <= ord(head[-2]) <= 0x30FA or head[-2] == "\u30fc"):
            return True
    if head.endswith(("達", "等", "共", "ども")):
        stem = head[:-2] if head.endswith("ども") else head[:-1]
        if stem.endswith(_JA_PLURAL_STEMS) and not (stem.endswith("人") and _ZH_SHORT_NAME_RE.fullmatch(stem)):
            return True
    if ((_ZH_SINGLE_COUNT_RE.match(head) and _ZH_CROWD_NOUN_RE.search(head))
            or (head[0] in "男女" and _ZH_CROWD_NOUN_RE.fullmatch(head, 1))):
        return False
    if head.endswith("スペア"):
        return False
    if not head.startswith("第") and any(head.endswith(word) for word in _CJK_GROUP_SUFFIX_WORDS):
        return True
    if _CJK_COUNT_CLASSIFIER_PREFIX_RE.match(head) or _CJK_DIGIT_OR_PAIR_PREFIX_RE.match(head):
        return True
    if _CJK_LIANG_PREFIX_RE.match(head):
        return True
    if _CJK_ZHONG_PREFIX_RE.match(head):
        return True
    return False


def _is_korean_group_speaker_label(text):
    """True when a Hangul speaker label denotes a plural or collective group (#4219).

    Handles Korean plural ``-들`` (``사람들``, ``병사들``, ``마을 사람들``, ``아들들``) and
    collective nouns while keeping singular ``-들`` words (``아들``, ``큰아들``, ``버들``)
    and singular possessive heads (``병사들의 대장``, ``왕의 아들``) unblocked.
    """
    text = text.rstrip("。．.!！?？")
    if _KO_PAREN_TAG_RE.search(text):
        return True
    head = text
    if "의" in head:
        _, right = head.rsplit("의", 1)
        right = right.strip()
        if right:
            head = right
    words = head.split()
    if not words:
        return False
    last_word = words[-1]
    if head in _KO_GROUP_WORDS or last_word in _KO_GROUP_WORDS:
        return True
    if (len(last_word) >= 2 and last_word.endswith("들")
            and 0xAC00 <= ord(last_word[-2]) <= 0xD7A3
            and not last_word.endswith("아들")
            and not _is_ko_singular_deul_name(last_word)):
        return True
    return False


def _fold_eu_word(word):
    folded = word.lower().replace("ё", "е").replace("œ", "oe")
    return "".join(
        _fold_optional_accent(char) if ord(char) >= 128 else char
        for char in folded
    )


def _belongs_to_one_person(words, folded, index, prep_index):
    """Does the conjunction continue one person's description or name their relatives?"""
    if words[index] == "и" and prep_index > index:
        # СЫН ИВАНА И МАРИИ. ЦАРЬ ИВАН И МАРИЯ and ДЕТИ ИВАНА И МАРИИ are groups.
        left, right = words[index - 1], words[index + 1]
        return (index == 2 and len(words) == 4 and not words[0].endswith(("ы", "и", "е"))
                and words[0] not in _RU_PLURAL_DETERMINERS
                and left[-1] in "аяыи" and right[-1] in "аяыи" and (left[-1] in "ыи" or right[-1] in "ыи"))
    if prep_index >= index:
        return False
    head, prep, following = folded[prep_index - 1], folded[prep_index], folded[index + 1]
    if (prep == "de" and index == len(words) - 2 and folded[index - 1] in _FR_PERSON_NAMES and following in _FR_PERSON_NAMES
            and folded[0] in _FR_SINGULAR_DETERMINERS):
        return True  # LE CHIEN DE JEAN ET MARIE
    if (prep in ("de", "di", "von", "des") and (head in _EU_RELATION_NOUNS or prep != "de" and head.endswith(_DE_KIN_ENDINGS))
            and folded[0] not in (_FR_PLURAL_DETERMINERS | _ES_PLURAL_DETERMINERS | _IT_PLURAL_DETERMINERS | _PT_PLURAL_DETERMINERS)):  # LES FILS DE JEAN ET MARIE
        if index == len(words) - 2:
            return following not in _EU_GROUP_STARTS
        # DER SOHN DES GRAFEN UND DER GRÄFIN, but DER SOHN DES GRAFEN UND DER WIRT.
        return (prep == "des" and index == len(words) - 3
                and (following == "des" or following == "der" and folded[-1].endswith("in")))
    if (words[index] == "e" and prep in ("de", "di") and index == len(words) - 2 and folded[0] in _IT_PT_ES_SINGULAR_DETERMINERS):
        return True  # IL SERVO DI MARCO E LUCIA
    if (prep == "von" and index == len(words) - 2 and (folded[0] in ("der", "ein") or folded[0] in ("die", "eine") and head.endswith("in"))
            and _DE_NOBLE_TITLES.isdisjoint(folded[:prep_index])):
        return following not in _DE_PERSON_NOUNS and following not in _DE_NOBLE_TITLES  # DER LEHRER VON MAX UND MORITZ
    if prep not in _EU_ATTRIBUTE_PREPOSITIONS:
        return False
    if words[index] == "und" and following in ("dem", "den", "einem", "einen", "einer"):
        return True  # A second speaker would take the nominative.
    if prep == "sans" and folded[index - 1] in _EU_RELATION_NOUNS and following in _EU_RELATION_NOUNS:
        return True
    if (following in _EU_GROUP_STARTS or following in _EU_PERSONAL_TITLES or following in _EU_COLLECTIVE_OR_PLURAL_HEADS
            or following in _EU_RELATION_NOUNS):
        return False
    if words[index] == "и":
        # A second speaker is in the nominative: ЧЕЛОВЕК В ШЛЯПЕ И ИВАН, but В ШЛЯПЕ И ОЧКАХ.
        right = words[index + 1]
        return right not in _RU_NAMES_IN_Y and (right.endswith(("е", "и", "х", "м", "й", "ю", "го"))
                                                or prep == "без")
    if words[index] == "und" and index < len(words) - 2:
        # MIT HUT UND LANGEM MANTEL, but not UND HAUPTMANN WEBER.
        return (prep == "mit" and index == len(words) - 3 and following not in _DE_PERSON_NAMES
                and (following.endswith("em") or index == prep_index + 3
                     and folded[prep_index + 1].endswith(("em", "en", "er")) and following.endswith(("en", "er"))))
    return not (following in _DE_PERSON_NOUNS or following in _DE_PERSON_NAMES or following in _FR_PERSON_NOUNS
                or following in _FR_PERSON_STARTS or following in _FR_PERSON_NAMES)


def _has_coordinated_adjectives(words, folded, index, listed):
    # Find the adjective after the conjunction, skipping a degree word or phrase.
    conjunction = words[index]
    if conjunction not in _EU_CONJUNCTIONS:
        return False
    terms = words if conjunction == "и" else folded
    # In EIN GROSSER, SCHLANKER UND BLONDER MANN the whole list occupies one
    # adjective position. Keep the original indices for the noun and its complement.
    position = index - listed
    right_at = index + 1
    if conjunction == "et" and words[right_at:right_at + 2] == ["un", "peu"] and right_at + 2 < len(words):
        right_at += 2
    elif terms[right_at] in _COORDINATION_DEGREE_WORDS[conjunction] or (conjunction == "et" and terms[right_at].endswith("ment")):
        # Before a French noun leave room for that noun: FORT ROI vs FORT COURAGEUSE ÉCUYÈRE.
        needs_noun = conjunction == "et" and position == 2 and words[0] in _FR_SINGULAR_DETERMINERS
        if right_at + 1 + needs_noun < len(words):
            right_at += 1
    left, right = terms[index - 1], terms[right_at]
    if any((left.startswith(a) and right.startswith(b)) or (left.startswith(b) and right.startswith(a))
           for a, b in _EU_CONTRASTING_STEMS):
        return False
    after_right = len(words) - right_at - 1
    if conjunction == "и":
        if left in _RU_NAMES_IN_Y or right in _RU_NAMES_IN_Y:
            return False
        noun = words[right_at + 1] if after_right else words[0]
        if noun in _EU_PREPOSITIONS or _RU_ORDINAL_RE.fullmatch(right) or noun.endswith(("ы", "и", "ые", "ие")):
            return False
        if position >= 2 and words[0] in _RU_ADJECTIVE_PREFIXES:
            position -= 1
        if (position == 1 and after_right) or (index >= 2 and position <= 2 and not after_right):
            return any(left.endswith(endings) and right.endswith(endings) for endings in _RU_ADJECTIVE_ENDINGS)
        return (position == 2 and words[0].isdecimal() and left in ("й", "я", "е")
                and right.startswith(("последн", "единственн")))
    if conjunction == "und":
        article = words[0]
        if left in _DE_PERSON_NAMES and right in _DE_PERSON_NAMES:
            return False
        if not after_right:
            if right in _DE_PERSON_NOUNS or right in _EU_RELATION_NOUNS or right in _EU_COLLECTIVE_OR_PLURAL_HEADS:
                return False
            if (position == 3 and article in ("ein", "eine")) or (position == 2 and folded[0] in _DE_PERSON_NOUNS):
                return True
            return words == ["der", "dichter", "und", "denker"]
        if (right in _EU_LEADING_WORDS
                or left.startswith(_DE_ORDINAL_STEMS) and right.startswith(_DE_ORDINAL_STEMS)
                or {left[:4], right[:4]} == {"link", "rech"}):
            return False
        # DIE MUTTER UND TOCHTER KELLER: -er and -es mark an adjective after "ein".
        if position == 1 and folded[right_at + 1] in _DE_PERSON_NOUNS:
            endings = ("er", "es", "e")
        elif position != 2:
            return False
        elif article in ("den", "einen"):
            endings = ("en",)
        elif article == "ein":
            endings = ("er", "es")
        elif article in ("der", "die", "das", "eine", "dieser", "diese", "dieses", "jener", "jene", "jenes"):
            endings = ("e",)
        else:
            return False
        return any(left.endswith(end) and right.endswith(end) for end in endings)
    # French allows adjectives before or after a noun. Without an article,
    # require the noun itself to identify a person, as in HOMME GRAND ET MINCE.
    if words[0] not in _FR_SINGULAR_DETERMINERS:
        if words[0] in _EU_GROUP_STARTS:
            return False
        if (_FR_PERSON_NOUNS.isdisjoint(folded[:min(2, index)])
                and not (position == 1 and after_right == 1 and folded[-1] in _FR_PERSON_NOUNS)):
            return False
        position += 1
    if (right in _EU_LEADING_WORDS or right in _FR_PLURAL_DETERMINERS or right in _FR_PERSON_STARTS
            or left in _FR_PERSON_NOUNS or right in _FR_PERSON_NOUNS):
        return False
    if position == 2 and after_right == 1:
        return left not in _FR_PERSON_STARTS and right not in _FR_PERSON_NAMES
    if position >= 3 and not (left in _FR_PERSON_NAMES and right in _FR_PERSON_NAMES):
        # A trailing physical description can start with À, AU, or AUX.
        return after_right == 0 or (
            after_right >= 2 and left not in _FR_PERSON_NAMES and right not in _FR_PERSON_NAMES
            and words[right_at + 1] in ("de", "d", "du", "des", "à", "au", "aux"))
    return False


def _is_european_group_speaker_label(text):
    if _MULTILINGUAL_PAREN_TAG_RE.search(text.upper()):
        return True
    matches = list(_EU_WORD_RE.finditer(text))
    if not matches:
        return False
    raw_words = [match.group(0).lower() for match in matches]
    folded_words = [_fold_eu_word(word) for word in raw_words]
    prep_index = len(folded_words)
    for i in range(1, len(folded_words) - 1):
        if folded_words[i] in _EU_PREPOSITIONS or folded_words[i] in _DE_GENITIVE_STARTS:
            prep_index = i
            break
    head_raw = raw_words[:prep_index]
    head_folded = folded_words[:prep_index]
    if len(folded_words) >= 3:
        listed = 0
        for i in range(1, len(folded_words) - 1):
            if i >= 2 and text[matches[i - 2].end():matches[i - 1].start()].strip() == ",":
                listed += 1
            else:
                listed = 0
            # Compare the word as written: й folds to и, and 1-й гость is one guest.
            word = raw_words[i]
            if word not in _EU_CONJUNCTIONS and word not in ("y", "e"):
                continue
            if (text.startswith((".", "．"), matches[i].end()) or _has_coordinated_adjectives(raw_words, folded_words, i, listed)
                    or _belongs_to_one_person(raw_words, folded_words, i, prep_index)):
                continue
            if (word == "et" and i >= 2 and i == len(raw_words) - 2
                    and folded_words[i - 1] in _FR_APPOSITIVE_OCCUPATIONS
                    and folded_words[i + 1] in _FR_APPOSITIVE_OCCUPATIONS
                    and text[matches[i - 2].end():matches[i - 1].start()].strip() == ","):
                continue
            if prep_index < i and folded_words[i + 1] in _EU_PREPOSITIONS:
                continue  # LE ROI DE FRANCE ET DE NAVARRE
            if word == "und" and folded_words[i + 1] == "zu" and i + 2 < len(raw_words):
                continue
            if prep_index + 1 < i and i == len(raw_words) - 2:
                # A compound title can end in two place names or two children's names.
                if (word == "und" and folded_words[prep_index] == "von"
                        and (not _DE_NOBLE_TITLES.isdisjoint(head_folded)
                             or folded_words[prep_index + 1:prep_index + 3] == ["und", "zu"])
                        and folded_words[-1] not in _DE_NOBLE_TITLES and folded_words[-1] not in _DE_PERSON_NOUNS):
                    continue
            # Two initials before a surname, except Я ("I") as in Я и Пётр.
            if (word == "и" and i == 1 and len(raw_words) == 3 and len(raw_words[-1]) > 1
                    and raw_words[0] != "я" and re.fullmatch("[а-яё]", raw_words[0])):
                continue
            if word in _EU_CONJUNCTIONS and (folded_words[i - 1], folded_words[i + 1]) != ("von", "zu"):
                return True
            if word == "y" and folded_words[i + 1] in _ES_PERSON_STARTS:
                return True
            if word == "e":
                next_word = folded_words[i + 1]
                prev_word = folded_words[i - 1]
                is_en_titled = folded_words[0] in _EN_MIDDLE_INITIAL_TITLES
                is_middle_initial_pos = i == 1 or (i == 2 and folded_words[0] in _EU_PERSONAL_TITLES)
                if (next_word in _IT_PT_ES_E_TITLES
                        or (next_word in _IT_PT_ES_E_UNAMBIGUOUS_DETERMINERS and i + 2 < len(folded_words))):
                    return True
                if (next_word in _IT_PT_ES_E_SURNAME_PARTICLE_ARTICLES
                        and i + 2 < len(folded_words)
                        and text[matches[i + 1].end():matches[i + 2].start()].isspace()
                        and (folded_words[0] in _IT_PT_ES_E_LEFT_STARTS
                             or folded_words[i + 2] in _IT_PT_ES_E_PAIR_NOUNS
                             or folded_words[i + 2] in _EU_COLLECTIVE_OR_PLURAL_HEADS
                             or folded_words[i + 2] in _EU_PERSONAL_TITLES)):
                    return True
                if (next_word in _IT_PT_ES_E_PERSON_STARTS
                        and next_word not in _IT_PT_ES_E_SURNAME_PARTICLE_ARTICLES
                        and not is_en_titled
                        and (not is_middle_initial_pos
                             or folded_words[0] in _IT_PT_ES_E_LEFT_STARTS
                             or next_word in _IT_PT_ES_E_UNAMBIGUOUS_RIGHT_NAMES)):
                    return True
                # PADRE E FIGLIO are two people. UN PADRE E MARITO is one: the second noun has no article of its own.
                if (prev_word in _IT_PT_ES_E_PAIR_NOUNS and next_word in _IT_PT_ES_E_PAIR_NOUNS
                        and folded_words[0] not in _IT_PT_ES_SINGULAR_DETERMINERS):
                    return True
    if prep_index < len(folded_words) and folded_words[prep_index] in _EU_PARTITIVE_PREPOSITIONS:
        if head_folded[-1] in _EU_PARTITIVE_QUANTIFIERS:
            return True
    if head_folded[0] in _EU_PERSONAL_TITLES:
        return False
    if tuple(head_folded) in _EU_EXACT_PHRASES:
        return True
    last_raw = head_raw[-1].replace("ё", "е")
    last_folded = head_folded[-1]
    if len(head_folded) == 1:
        if last_folded in _EU_BARE_NAMES:
            return False
    elif not (head_folded[0] in _EU_GROUP_STARTS or head_raw[0] in _DE_PLURAL_DETERMINERS
              or head_raw[0].endswith(("ые", "ие"))):
        return False
    if last_raw in _EU_COLLECTIVE_OR_PLURAL_HEADS or last_folded in _EU_COLLECTIVE_OR_PLURAL_HEADS:
        return True
    if len(last_raw) >= 8 and last_raw.endswith("innen"):
        return True
    if len(head_folded) >= 2:
        first_raw = head_raw[0].replace("ё", "е")
        first_folded = head_folded[0]
        if first_raw in _DE_PLURAL_DETERMINERS or first_folded in _DE_PLURAL_DETERMINERS:
            if last_raw in _DE_ZERO_PLURAL_NOUNS:
                return True
        if first_folded in _FR_PLURAL_DETERMINERS:
            if last_folded in _FR_EXTRA_PLURAL_HEADS:
                return True
            if (len(last_folded) >= 4 and last_folded[-1] in ("s", "x")
                    and last_folded not in _FR_EXCLUDED_S_WORDS
                    and (first_folded not in ("les", "dix") or last_folded.endswith(_FR_PLURAL_ENDINGS))
                    and not last_folded.endswith(("ss", "us", "is", "os", "as"))):
                return True
        if first_folded in _ES_PLURAL_DETERMINERS:
            if last_folded in _ES_EXTRA_PLURAL_HEADS:
                return True
            if (len(last_folded) >= 4 and last_folded.endswith("s")
                    and last_folded not in _FR_EXCLUDED_S_WORDS | _ES_NAME_TAILS
                    and not last_folded.endswith(("ss", "us", "is"))):
                return True
        if first_folded == "gli" and len(last_folded) >= 4 and last_folded.endswith("i"):
            return True
        # LE SIGNORE are ladies, but IL SIGNORE and SIGNORE are one gentleman.
        if last_folded == "signore" and (first_folded == "le" or first_folded in _IT_PLURAL_DETERMINERS):
            return True
        if first_folded in _PT_PLURAL_DETERMINERS:
            if last_raw == "pais":
                return True
            if (len(last_folded) >= 4 and last_folded.endswith("s")
                    and last_folded not in _FR_EXCLUDED_S_WORDS | _ES_NAME_TAILS
                    and not last_folded.endswith(("ss", "us", "is"))):
                return True
        if first_raw in _RU_PLURAL_DETERMINERS:
            return True
    return False


def is_group_mention(name):
    """True if a label contains a group word, even if it names one person, as in 'A MAN IN THE CROWD'."""
    return bool(_GROUP_KEYWORD_RE.search((name or "").upper()))


def _is_english_group_label(name):
    """The rule before #3588. A cast on disk was saved under it, so loading one must not refuse more than this."""
    return any(sep in name for sep in _ASCII_GROUP_SEPARATORS) or _has_english_group_words(name)


def _has_english_group_words(name):
    n = (name or "").upper()
    if re.search(r"\bAND\b", n):
        return True
    return is_group_mention(n) and not _is_one_person_label(n)


def is_group_speaker_label(name):
    """True if a speaker label denotes multiple characters speaking together
    (e.g. 'ALICE AND BOB', 'MARA/COLE (DUAL)', 'TWINS', 'CROWD', '众人',
    '村人たち', 'les gardes', 'die Soldaten', 'los soldados', 'толпа'). Such
    labels must never be merged into a single character — that would collapse
    two voices into one.
    A label that mentions a group but clearly names one person is not a group (#3576, #3588).
    Prefer one person for ambiguous labels to avoid splitting that person's voice."""
    return has_group_speaker_separator(name) or is_group_speaker_head(name)


def is_group_speaker_head(name):
    """Check words after the caller has checked separators on the full label.

    The cast builder also strips possessives and prepositional phrases before this step.
    """
    cleaned = unicodedata.normalize("NFC", remove_silent_word_characters(str(name or ""))).strip()
    if not cleaned:
        return False
    if _has_english_group_words(cleaned):
        return True
    if _HAS_CJK_OR_KANA_RE.search(cleaned) and _is_cjk_group_speaker_label(cleaned):
        return True
    if _HAS_HANGUL_RE.search(cleaned) and _is_korean_group_speaker_label(cleaned):
        return True
    return bool(_HAS_LATIN_OR_CYRILLIC_RE.search(cleaned)) and _is_european_group_speaker_label(cleaned)


def is_speaker_merge_allowed(variant, canonical, *, saved=False):
    """Protect narration and groups, allowing the same group's spelling.

    Protected labels are compared by the same NFC/casefold/word identity the
    alias index uses, so ``UN-KNOWN``/``un known`` cannot be used as a spelling
    variant to launder a merge into UNKNOWN (#2203-adjacent reserved-edge bug).
    ``saved`` keeps the old group rule for stored cast and registry aliases.
    """
    protected_keys = {_identity_key(name) for name in (
        "NARRATOR", "NARRATION", "NARRATIVE", "UNKNOWN")}
    if (_identity_key(variant) in protected_keys
            or _identity_key(canonical) in protected_keys):
        return False
    is_group = _is_english_group_label if saved else is_group_speaker_label
    if is_group(variant) or is_group(canonical):
        first = get_normalized_speaker_label(
            get_case_folded(unicodedata.normalize("NFC", variant)))
        second = get_normalized_speaker_label(
            get_case_folded(unicodedata.normalize("NFC", canonical)))
        # LES ELEVES and LES ÉLÈVES are one group, as JOSE and JOSÉ are one person.
        return first == second or _fold_eu_word(first) == _fold_eu_word(second)
    return True
