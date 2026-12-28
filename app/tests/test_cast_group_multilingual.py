"""Multilingual cast-list and speaker-identity group/plural merge guard tests (#3588).

Verifies Chinese, Japanese, and European group nouns, plural suffixes,
conjunctions, and fullwidth/CJK separators across speaker_identity and
cast_list without blocking individual non-English or English character names.
All test fixtures are synthetic.
"""

import hashlib
import json
import tempfile
import time
import unicodedata
import unittest
from pathlib import Path

import cast_list
import paul_cast_identity
import paul_cast_parsing
import paul_cast_parts
import speaker_identity
import three_pass_generate

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "faker_names.json"
FAKER_NAMES = sorted({
    name
    for pool in json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["names"].values()
    for name in pool
})

CHINESE_GROUP_LABELS = (
    "众人", "眾人", "村民们", "村民們", "士兵们", "孩子们", "人们", "他们",
    "两兄弟", "兩兄弟", "三兄弟", "两姐妹", "兄弟俩", "姐妹俩", "父子俩",
    "一家人", "全家人", "全家", "双胞胎", "雙胞胎", "夫妻", "夫妇", "父子", "母女",
    "一家三口", "一家四口人", "男女老少", "一男一女", "两个", "兩個", "甲乙", "丙丁", "军民", "軍民", "僧俗",
    "人群", "群众", "群眾", "大家", "大伙", "大伙儿", "所有人", "全员", "全体",
    "张三和李四", "林平和李文", "林黛玉和薛宝钗", "老王和小李", "张三与李四", "张三與李四",
    "张三跟李四", "张三及李四", "张三以及李四", "张三 和 李四", "他和她",
    "张三的母亲和李四的父亲", "老和尚和小和尚", "和尚与道士",
    "张三／李四", "张三＆李四", "张三＋李四", "张三、李四",
    "张三・李四", "李华・张华", "张丽・王丽", "王五･林黛玉",
    "一隊隊員們", "两位年轻、漂亮的女子", "张三、李四的老师", "双胞胎姐妹",
    "王与陈", "父亲和儿子", "两位身着和服的女子", "张三和李四的朋友们",
    "两个村民", "两名士兵", "三位老人", "几个孩子", "数名卫兵", "2个强盗",
    "两个年轻的士兵", "兩位受傷的警察", "两位警察的女儿们",
    "两个勇敢的村民", "两名非常年轻的战士", "两个年轻而勇敢的战士", "两个年轻的勇敢的士兵",
    "两位警察的三个年幼的孩子", "两位年轻的警察的女儿们", "三个穿制服的警察",
    "一群村民", "一伙强盗", "全体士兵", "所有村民", "各位来宾",
    "观众", "两名观众", "一群观众", "围观群众", "所有观众", "一名观众和一名士兵", "一队士兵", "一班学生", "所有者们",
    "一名观众和一名观众", "一个村庄的观众", "两名已经退休的警察", "两个红头发的孩子", "两个经验丰富的教师",
    "两位戴着眼镜的观众", "兩位拿著拐杖的老人", "一位警察的观众",
    "一名观众和两名观众", "男女观众", "女观众们",
    "一班学生们", "父母", "爸爸妈妈", "师兄弟", "众大臣",
    "众将", "众村民", "诸位", "二人", "两人", "三人", "2人", "3人",
    "村里的村民们", "张三的兄弟们", "张三（合唱）", "张三 (齐声)",
)

JAPANESE_GROUP_LABELS = (
    "みんな", "皆", "皆さん", "みなさん", "皆様", "全員", "一同", "群衆", "人々",
    "村人たち", "衛兵たち", "子供たち", "子どもたち", "僕たち", "私たち", "太郎たち",
    "村人ら", "彼ら", "彼女ら", "兵士ら", "衛兵ら", "太郎ら", "アリスら", "かれら", "ぼくら",
    "村人達", "衛兵達", "子供達", "兵士達", "彼達", "私達", "彼等",
    "両親", "騎士団", "兵士共", "町民達", "魔物ども", "人ども", "者ども", "おまえら",
    "二人", "三人", "四人", "ふたり", "2人", "3人", "二人組",
    "二人の男", "三人の兵士", "数人の村人", "大勢の村人", "複数の兵士",
    "田中さんと山田さん", "お母さんとお父さん", "二人の母親である春子と花子",
    "赤ずきんと狼", "田中くんと佐藤さん", "花子・明子", "清水・三浦", "太郎・次郎",
    "三人の警察官十一人", "三人の先生十一名",
    "双子", "ふたご", "三姉妹", "夫婦", "親子", "連中", "家族", "一家", "田中一家",
    "太郎と花子", "田中太郎と佐藤花子", "アリスとボブ", "太郎とアリス", "男と女",
    "たろう と はなこ", "太郎および花子", "村の男と町の女",
    "さくらとひなた", "ひなたとさくら", "たろうとはなこ", "さくらと太郎", "太郎とさくら",
    "太郎と若い女", "王と王妃", "太郎と美つ子", "太郎と美つ子さん",
    "花子と話していた男たち", "太郎と喧嘩した漁師さんたち", "三人の若い男",
    "佐藤・鈴木", "山本・高橋", "勇者・魔王", "美里・由里",
    "太郎・花子", "太郎･花子", "田中太郎・佐藤花子", "たろう・はなこ", "村人A・村人B", "ALICE・BOB",
    "太郎、花子", "太郎／花子", "太郎＆花子", "太郎＋花子",
    "10人の兵士", "若い男、背の高い男", "二人の若い、背の高い男", "一組のペア", "老人達",
    "花子・さくら", "村の村人たち", "城の衛兵たち", "太郎の友人たち", "太郎（全員）", "太郎 (斉唱)",
)

EUROPEAN_GROUP_LABELS = (
    # French
    "les gardes", "LES GARDES", "Les Gardes", "les soldats", "les villageois",
    "les hommes", "les femmes", "les enfants", "les jumeaux", "les jumelles",
    "les gardes du château", "les deux", "deux gardes", "trois soldats",
    "plusieurs soldats", "quelques villageois", "tous les hommes", "deux des gardes",
    "le roi de France et la reine", "les gardes du roi et du duc", "des gardes et des soldats",
    "Mme de Rênal et Julien", "Fürst von Thun und die Königin", "Hugo von Bonn und Paul",
    "Fürst von Thun und König", "Павел и слепой музыкант", "Старые и молодые музыканты",
    "Первый и второй стражник", "Первая и вторая гостья",
    "Un homme et une femme", "Der Alte und der König", "La madre y la hija",
    "el padre de Juan y la madre de Ana", "А и Б", "Я и Пётр",
    "la foule", "le chœur", "le choeur", "tout le monde", "la police", "le couple",
    "le jury", "l'équipe", "Alice et Bob", "M. et Mme Morrel", "le roi et la reine",
    "Alice (chœur)", "Alice (tous)",
    # German
    "die Soldaten", "DIE SOLDATEN", "Die Soldaten", "die Wachen", "die Männer",
    "die Frauen", "die Kinder", "die Leute", "die Menschen", "die Brüder",
    "die Schwestern", "die Zwillinge", "die Soldaten der Stadt", "die Wächter",
    "die Dorfbewohner", "die Mädchen", "die Königinnen", "die Lehrerinnen",
    "Soldaten", "zwei Männer", "drei Soldaten", "alle Wachen", "beide Brüder",
    "zwei der Soldaten", "zwei meiner Freunde", "alle von ihnen", "die Menge", "Menschenmenge",
    "der Chor", "die Familie", "die Polizei", "das Paar", "das Ehepaar",
    "Hans und Gretel", "Herr und Frau Keller", "Hans (Chor)", "Hans (alle)",
    # Spanish
    "los soldados", "LOS SOLDADOS", "Los Soldados", "las mujeres", "los hombres",
    "los guardias", "los aldeanos", "los niños", "los ninos", "los gemelos",
    "los soldados del rey", "los dos", "dos soldados", "tres hombres",
    "varios guardias", "todos los soldados", "dos de los soldados",
    "la multitud", "el coro", "la familia", "la pareja", "la policía", "el jurado",
    "Juan y María", "don Diego y doña Inés", "el rey y la reina", "Juan (coro)",
    # Russian
    "толпа", "ТОЛПА", "Толпа", "хор", "группа", "семья", "близнецы", "люди",
    "все", "оба", "обе", "солдаты", "стражники", "мужчины", "женщины", "дети",
    "братья", "сёстры", "сестры", "друзья", "соседи", "разбойники", "голоса",
    "два солдата", "две женщины", "три стражника", "двое мужчин", "несколько человек",
    "все жители", "двое из стражников", "все из них",
    "1-й гость и 2-й гость", "князь Андрей и Наташа",
    "Иван и Мария", "Пётр и Павел", "И. И. Иванов и А. И. Петров", "Иван (хором)", "Иван (все)",
    # Italian / Portuguese
    "la folla", "gli uomini", "le guardie", "i soldati", "a multidão",
    "os soldados", "as mulheres",
)

INDIVIDUAL_NON_ENGLISH_LABELS = (
    # Chinese names & singular descriptions
    "林黛玉", "张三", "李四", "王熙凤", "诸葛亮", "郑和", "和珅",
    "和尚", "老和尚", "小和尚", "大和尚", "王和平", "李和明", "张志和",
    "二哥", "三爷", "二小姐", "三少爷", "二郎", "三郎", "小二", "老二",
    "百里明", "万老板", "双儿", "黑衣人", "年轻人", "花园里的男人",
    "人群中的男人", "村民们的村长", "两兄弟的母亲", "张三和李四的母亲",
    "师父", "老板", "村民", "士兵", "卫兵", "兄弟", "约翰·史密斯",
    "温和的老人", "温和男人", "和平使者", "两仪", "一位戴着眼镜的观众", "一位拿著拐杖的觀眾",
    # Japanese names & singular descriptions
    "田中太郎", "田中花子", "太郎", "花子", "次郎", "白石しのぶ",
    "しのぶ", "ほのか", "あやの", "のり子", "若紫", "清",
    "ノラ・ベルク", "ジョン・スミス", "シャーロック・ホームズ", "メアリー・アン・エヴァンス",
    "庭の男", "先生", "少年", "紫の上", "隣のおじさん", "あのひと",
    "社長", "門番の男", "門番", "太った男", "傷のある男", "老婆", "太郎と喧嘩した漁師さん",
    "群衆の男", "群衆の中の男", "双子の母", "村人たちの長", "太郎と花子の母",
    "さくら", "そら", "あきら", "うらら", "たから", "きら", "くらら", "のら", "さら",
    "白石さくら", "はやと", "みなと", "まこと", "さとる", "さとみ", "ひとみ", "ことみ",
    "おとこ", "おとうさん", "佐藤ともこ", "田中とみこ", "田中さとる", "みさと様",
    "伊達", "安達", "林志達", "友達", "子供", "皆川", "三浦", "二宮", "三宅",
    "和子", "田中和子", "佐藤和也", "山田和夫", "和田太郎", "自ら",
    # French
    "Le Comte", "L'Abbé", "La vieille femme", "d'Artagnan", "Mme Morrel",
    "Monsieur Morrel", "Dantès", "Votre Majesté", "Le capitaine des gardes",
    "La mère des jumeaux", "Un homme dans la foule", "Le chef du groupe", "Le villageois",
    # German
    "die alte Frau", "die Frau", "die Mutter", "die Königin", "die Ärztin",
    "der alte Mann", "der Hauptmann", "der Schmied", "der Wächter", "das Mädchen",
    "der Dorfbewohner", "der Bruder", "Frau Keller", "von Aarfeld", "Ludwig von Aarfeld",
    "Eure Hoheit", "der Hauptmann der Soldaten", "die Mutter der Zwillinge",
    "der Anführer einer Bande", "die Mutter meiner Freunde",
    "ein Mann in der Menge", "Peter Stamm", "die Frau in der Menge",
    # Spanish
    "don Diego", "Inés del Río", "señor Ortega", "señora Ortega", "el Capitán",
    "el policía", "el soldado", "el capitán de los soldados", "la madre de los gemelos",
    "un hombre en la multitud", "Carlos de los Santos", "María de las Mercedes",
    # Russian
    "Анна Петровна", "Родя", "господин Крылов", "высокий мужчина", "Иван", "Мария",
    "человек в толпе", "капитан стражи", "мать близнецов", "солдат", "стражник",
    # English false-positive controls
    "Les Brown", "Les Jones", "Les Miles", "Les Paul", "Des Smith",
    "John Y. Smith", "John Y. Martin", "John Y. Diego", "Mr. Y Smith", "THE RAT", "ALICE", "ANDREW",
    "A MAN IN THE CROWD", "THE MOTHER OF THE TWINS", "THE CAPTAIN OF THE GUARDS",
    "THE MAN FROM LOS ANGELES", "JOHN DONNE", "MARTIN AMIS", "LES ROBERTS", "LES MATTHEWS", "MARY Y SMITH",
    # A person whose label has a plural, a joining word or a separator in it
    "ジョン・H・ワトソン", "デイヴィッド･H･コール", "C・オーギュスト・デュパン", "ヴァン・ヘルシング教授", "シャーロック・ホームズ氏", "怪盗アルセーヌ・ルパン",
    "ジャン＝ポール・マラー", "佐々木与次郎", "佐藤和佳奈", "山田和一郎", "長屋の与太郎", "二位尼", "三位中将", "二人の母", "2人目",
    "两位警察的女儿", "一对夫妻的女儿", "三位教练的翻译",
    "三位年轻的教练的翻译", "兩位受傷的警察的女兒", "两个年轻的士兵的队长", "两个年轻人的父亲",
    "一群学生的校长", "两个孩子的老师的女儿", "一家三口的邻居", "读者", "讀者",
    "夏洛克・福尔摩斯", "威廉・莎士比亚", "弗里德里希・尼采", "乔治・华盛顿", "玛丽・居里", "约翰・肯尼迪",
    "喬治･華盛頓", "查尔斯・狄更斯", "海伦・凯勒", "马克・吐温", "维克多・雨果",
    "与謝野・晶子", "芥川・龍之介", "佐藤・花子", "田中･太郎", "佐々木・陽子",
    "李白・太白", "宫泽・贤治", "川端・康成", "課長補佐・鈴木",
    "清水・花子", "三浦・花子", "金子・花子", "久保・太郎", "松尾・花子", "竹内・太郎",
    "松尾･太郎", "清水・陽子", "宮沢・賢治", "田中ともこさん", "渡辺・さくら", "宮部･みゆき", "身着和服女子",
    "红色高跟鞋女人", "当地和事老人", "年轻、漂亮的女子", "高大、英俊的男人", "若い、背の高い男", "院长、教授张三",
    "一班副班长", "一队副队长", "一隊副隊長", "一班副班長", "一班老师", "一队队员", "10人隊長", "一对一老师",
    "徐志摩・诗人", "尹东柱・诗人", "哥们", "书法大家", "シェークスペア", "張人達",
    "Старый и слепой музыкант", "Молодая и красивая женщина", "1-й и последний гость", "Un homme grand et maigre",
    "Le vieux et sage roi", "Der alte und weise König", "Ein großer und dicker Mann",
    "Mignard, Peintre et Architecte", "Coreth von und zu Coredo und Starkenberg", "KARL UND ZU STEIN", "Drinnen",
    "二人の母親である春子", "三人の母親一人", "二人の先生1名",
    "子ども", "こども", "みなとみらい", "やまとなでしこ", "まことさま", "両親の娘", "騎士団の団長", "町民達の長",
    "АЛЕКСАНДР И. ПЕТРОВ", "МАРИЯ И.ВОЛКОВА", "ПЕТРОВ И. А.",
    "И. И. Иванов", "Иванов И. И.", "А. И. Иванов", "П. И. Чайковский", "А. И. Солженицын",
    "Н. И. Иванов", "И.И.Иванов", "А. И． Петров", "Jean Et. Durand", "Herr Und. Weber",
    "Михаил И． Петров", "von und zu Hohenberg", "乔治・史密斯",
    "1-й гость", "2-Й СТРАЖНИК", "3-й голос из народа", "21-й солдат", "Николай 2-й Кровавый",
    "LE ROI DE FRANCE ET DE NAVARRE", "la mère de Paul et de Marie", "el rey de Castilla y de León",
    "FÜRST VON THUN UND HOHENSTEIN", "Prinz Albert von Sachsen-Coburg und Gotha",
    "DER KÖNIG VON UNGARN UND BÖHMEN", "LA MADRE DE JUAN Y PEDRO", "А И КУПРИН",
    "1名观众", "一名热心的群众", "一位年轻而勇敢的听众", "前排的一名观众", "一位女听众",
    "一位普通的观众", "一名幸运的听众", "一位刚到的群众",
    "一名观众", "一位观众", "一位聽眾", "一名群众", "一个老百姓", "一名年轻的观众", "女观众", "台下的女观众", "一名官兵",
    "一队队长", "一队长", "一班班长", "一班班主任", "一隊長", "所有者", "馬の所有者",
    "花子と話していた男", "原田と呼ばれた男", "探偵と名乗る男", "犬と暮らす老人", "野村と云ふ男", "三人の子を持つ母",
    "かまいたち", "藤原親子", "金子達", "两个孩子的母亲", "一群强盗的首领", "众人之首", "两广总督", "少林和尚玄慈", "人民共和国士兵", "古埃及女王", "第三人",
    "EINER DER MÄNNER", "ANFÜHRER DER BANDITEN", "MUTTER DER ZWILLINGE", "HANS VOLK", "Volk", "DONNE", "AMIS", "Jurado", "die Reisende", "Karl von und zu Liechtenstein",
    "отец девочки", "мать девушки", "муж сестры", "командир группы", "le maître d'équipage", "chef d'équipe",
    "uomo della folla", "o homem da multidão", "médico da família", "José Ortega y Gasset", "Ramón y Cajal", "dos Santos", "Rosa Jurado",
)

# Main loads such a cast. So must every later version, even if the alias is a group.
SAVED_CASTS = (
    {"name": "ジョン・H・ワトソン", "aliases": ["ワトソン"]},
    {"name": "HANS KELLER", "aliases": ["EINER DER MÄNNER"]},
    {"name": "张三", "aliases": ["众人"]},
    {"name": "PIERRE", "aliases": ["LES GARDES"]},
)


class MultilingualCastGroupGuardTests(unittest.TestCase):
    def test_chinese_group_labels_detected_by_both_helpers(self):
        for label in CHINESE_GROUP_LABELS:
            with self.subTest(label=label):
                self.assertIs(True, speaker_identity.is_group_speaker_label(label))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(label))

    def test_japanese_group_labels_detected_by_both_helpers(self):
        for label in JAPANESE_GROUP_LABELS:
            with self.subTest(label=label):
                self.assertIs(True, speaker_identity.is_group_speaker_label(label))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(label))

    def test_european_group_labels_detected_by_both_helpers(self):
        for label in EUROPEAN_GROUP_LABELS:
            with self.subTest(label=label):
                self.assertIs(True, speaker_identity.is_group_speaker_label(label))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(label))

    def test_individual_non_english_and_control_labels_unblocked(self):
        for label in INDIVIDUAL_NON_ENGLISH_LABELS:
            with self.subTest(label=label):
                self.assertIs(False, speaker_identity.is_group_speaker_label(label))
                self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(label))

    def test_all_faker_international_names_unblocked(self):
        for name in FAKER_NAMES:
            with self.subTest(name=name):
                self.assertIs(False, speaker_identity.is_group_speaker_label(name))
                self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(name))

    def test_english_helper_parity_preserved(self):
        # English plural/collective nouns that only cast_list guarded must keep exact main parity.
        for label in ("THE GUARDS", "THE POLICE", "THE FAMILY", "THE JURY", "THE TEAM", "THE COUPLE"):
            with self.subTest(label=label):
                self.assertIs(False, speaker_identity.is_group_speaker_label(label))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(label))

    def test_normalization_invariance_case_nfd_and_silent_chars(self):
        for label in ("les gardes", "die Soldaten", "los soldados", "толпа", "村人たち", "村民们", "张三／李四"):
            variants = (
                label.lower(),
                label.upper(),
                f"  {label}  ",
                unicodedata.normalize("NFD", label),
                f"\u00ad{label}\u2060",
            )
            for variant in variants:
                with self.subTest(label=label, variant=variant):
                    self.assertIs(True, speaker_identity.is_group_speaker_label(variant))
                    self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(variant))

    def test_parse_and_merge_reject_multilingual_group_rows(self):
        cases = (
            ("zh_crowd", "众人说道。张三说道。李四说道。", "众人", ["张三", "李四"]),
            ("zh_plural", "村民们说道。张三说道。李四说道。", "村民们", ["张三", "李四"]),
            ("zh_brothers", "两兄弟说道。张三说道。李四说道。", "两兄弟", ["张三", "李四"]),
            ("zh_family", "一家人说道。张三说道。李四说道。", "一家人", ["张三", "李四"]),
            ("zh_conj", "张三和李四说道。张三说道。李四说道。", "张三和李四", ["张三", "李四"]),
            ("zh_fw_slash", "张三／李四说道。张三说道。李四说道。", "张三／李四", ["张三", "李四"]),
            ("zh_fw_amp", "张三＆李四说道。张三说道。李四说道。", "张三＆李四", ["张三", "李四"]),
            ("ja_everyone", "みんな言った。太郎は言った。花子は言った。", "みんな", ["太郎", "花子"]),
            ("ja_tachi", "村人たちは言った。太郎は言った。花子は言った。", "村人たち", ["太郎", "花子"]),
            ("ja_two", "二人は言った。太郎は言った。花子は言った。", "二人", ["太郎", "花子"]),
            ("ja_conj", "太郎と花子は言った。太郎は言った。花子は言った。", "太郎と花子", ["太郎", "花子"]),
            ("ja_dot", "太郎・花子は言った。太郎は言った。花子は言った。", "太郎・花子", ["太郎", "花子"]),
            ("ja_half_dot", "太郎･花子は言った。太郎は言った。花子は言った。", "太郎･花子", ["太郎", "花子"]),
            ("ja_sisters", "三姉妹は言った。春子は言った。花子は言った。", "三姉妹", ["春子", "花子"]),
            ("ja_comma", "太郎、花子は言った。太郎は言った。花子は言った。", "太郎、花子", ["太郎", "花子"]),
            ("fr_guards", "Alors les gardes parlèrent. Alors Pierre parla. Alors Luc parla.", "les gardes", ["Pierre", "Luc"]),
            ("de_soldiers", "Nun sprachen die Soldaten. Nun sprach Hans. Nun sprach Peter.", "die Soldaten", ["Hans", "Peter"]),
            ("es_soldiers", "Ahora los soldados hablaron. Ahora Juan habló. Ahora Pedro habló.", "los soldados", ["Juan", "Pedro"]),
            ("ru_crowd", "Тут крикнула Толпа. Тут сказал Иван. Тут сказала Мария.", "толпа", ["Иван", "Мария"]),
        )
        for tag, text, group_label, aliases in cases:
            with self.subTest(tag=tag):
                payload = json.dumps([{"name": group_label, "aliases": aliases}], ensure_ascii=False)
                parsed = cast_list.parse_cast_list(payload)
                self.assertEqual(1, len(parsed))
                expected_name = group_label.upper()
                expected_aliases = [alias.upper() for alias in aliases]

                # Admission refuses a group row trying to merge two individuals.
                reason = paul_cast_parts._get_group_rows_refusal_reason(parsed, text, set())
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, reason)

                # merge_cast_window drops every alias on the group row.
                merged, dropped, _ = cast_list.merge_cast_window([], parsed)
                self.assertEqual([{"name": expected_name, "aliases": []}], merged)
                self.assertEqual(
                    [(alias, expected_name, paul_cast_parsing._SEPARATE_SPEAKER_REASON) for alias in expected_aliases],
                    dropped,
                )

                # get_cast_without_refused_aliases drops every alias on the group row.
                cleaned, refused = cast_list.get_cast_without_refused_aliases(parsed)
                self.assertEqual([{"name": expected_name, "aliases": []}], cleaned)
                self.assertEqual(len(expected_aliases), len(refused))

                # _finalize_whole_book_cast keeps the individuals separate from the group.
                final_cast, *_ = paul_cast_parts._finalize_whole_book_cast(parsed, text)
                by_name = {row["name"]: row["aliases"] for row in final_cast}
                self.assertEqual([], by_name[expected_name])
                for alias in expected_aliases:
                    self.assertNotIn(alias, by_name[expected_name])

                # Alias registry publication refuses saving a group-to-person merge.
                with self.assertRaises(ValueError):
                    speaker_identity.get_saveable_alias_graph({expected_name: expected_aliases[0]})
                self.assertEqual({}, speaker_identity.get_resolved_speaker_merge_map({expected_aliases[0]: expected_name}))

                self.assertFalse(three_pass_generate.is_cast_alias_allowed(expected_aliases[0], expected_name))

    def test_cast_saved_before_the_guard_still_loads(self):
        for row in SAVED_CASTS:
            with self.subTest(row=row):
                loaded = three_pass_generate.get_cast_from_data([row])
                self.assertEqual({row["aliases"][0]: row["name"]}, loaded["alias_to_name"])
        for alias in ("THE CROWD", "ALICE AND BOB", "NARRATOR"):
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "protected cast alias"):
                three_pass_generate.get_cast_from_data([{"name": "TOM", "aliases": [alias]}])

    def test_existing_cast_keeps_its_digest_but_an_edit_cannot_add_a_group_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cast.json"
            for name, alias in (("张三", "众人"), ("三姉妹", "花子"), ("PIERRE", "LES GARDES"), ("太郎", "太郎･花子")):
                with self.subTest(name=name, alias=alias):
                    rows = [{"name": name, "aliases": [alias]}]
                    raw = json.dumps({"cast": rows, "provenance": {}}, ensure_ascii=False).encode()
                    path.write_bytes(raw)
                    loaded = three_pass_generate.load_cast(path)
                    self.assertEqual({alias: name}, loaded["alias_to_name"])
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), loaded["sha256"])
                    with self.assertRaisesRegex(ValueError, "protected cast alias"):
                        cast_list.save_cast_list(str(path), rows)
                    self.assertEqual(raw, path.read_bytes())

    def test_valid_individual_multilingual_cast_rows_pass_unblocked(self):
        cases = (
            ("zh_person", "林黛玉说道。黛玉说道。林妹妹说道。", "林黛玉", ["黛玉", "林妹妹"]),
            ("zh_owner", "王小雨说道。两位警察的女儿说道。", "王小雨", ["两位警察的女儿"]),
            ("zh_dot", "夏洛克・福尔摩斯说道。福尔摩斯说道。", "夏洛克・福尔摩斯", ["福尔摩斯"]),
            ("ja_family", "与謝野・晶子は言った。晶子は言った。", "与謝野・晶子", ["晶子"]),
            ("ru_initial", "Тут П. И. Чайковский сказал. Чайковский ответил.", "П. И. Чайковский", ["Чайковский"]),
            ("ja_person", "田中太郎は言った。太郎は言った。田中は言った。", "田中太郎", ["太郎", "田中"]),
            ("ja_katakana_dot", "ノラ・ベルクは言った。ノラは言った。銀狐は言った。", "ノラ・ベルク", ["ノラ", "銀狐"]),
            ("de_fem_sg", "Nun sprach die alte Frau. Nun sprach Frau Keller. Nun sprach Anna.", "die alte Frau", ["Frau Keller", "Anna"]),
            ("fr_sg", "Alors le Comte parla. Alors Monsieur Morrel parla.", "le Comte", ["Monsieur Morrel"]),
            ("es_sg", "Ahora don Diego habló. Ahora Diego habló.", "don Diego", ["Diego"]),
            ("ru_sg", "Тут Анна Петровна сказала. Тут Анна сказала.", "Анна Петровна", ["Анна"]),
        )
        for tag, text, name, aliases in cases:
            with self.subTest(tag=tag):
                payload = json.dumps([{"name": name, "aliases": aliases}], ensure_ascii=False)
                parsed = cast_list.parse_cast_list(payload)
                expected_name = name.upper()
                expected_aliases = [alias.upper() for alias in aliases]

                self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(parsed, text, set()))
                merged, dropped, _ = cast_list.merge_cast_window([], parsed)
                self.assertEqual([{"name": expected_name, "aliases": expected_aliases}], merged)
                self.assertEqual([], dropped)

                cleaned, refused = cast_list.get_cast_without_refused_aliases(parsed)
                self.assertEqual([{"name": expected_name, "aliases": expected_aliases}], cleaned)
                self.assertEqual([], refused)

                self.assertEqual(
                    {expected_aliases[0]: expected_name},
                    speaker_identity.get_saveable_alias_graph({expected_aliases[0]: expected_name}),
                )

    def test_incremental_reply_rows_keep_protected_groups_out_of_description_merges(self):
        text = "衛兵たちは言った。庭の男は言った。太郎は言った。"
        named, described, dropped = paul_cast_identity._get_reply_rows(
            [{"name": "衛兵たち", "aliases": ["庭の男"]}], [], [], {}, text,
        )
        self.assertEqual([{"name": "衛兵たち", "aliases": ["庭の男"]}], named)
        self.assertEqual([], described)
        self.assertEqual([], dropped)

        named2, described2, dropped2 = paul_cast_identity._get_reply_rows(
            [{"name": "庭の男", "aliases": ["衛兵たち"]}],
            [{"name": "衛兵たち", "aliases": []}],
            [{"name": "衛兵たち", "aliases": []}],
            {},
            text,
        )
        self.assertEqual([], named2)
        self.assertEqual([[speaker_identity.get_speaker_identity_key("庭の男")]], described2)
        self.assertEqual([("衛兵たち", "庭の男", paul_cast_parsing._SEPARATE_SPEAKER_REASON)], dropped2)

    def test_english_protected_labels_do_not_link_descriptions(self):
        for label in ("ALICE AND BOB", "NARRATOR", "UNKNOWN"):
            with self.subTest(label=label):
                row = {"name": label, "aliases": ["THE GUARD"]}
                named, described, _ = paul_cast_identity._get_reply_rows([row], [], [], {}, "The guard said.")
                self.assertEqual([row], named)
                self.assertEqual([], described)

    def test_counted_descriptions_and_appositions_keep_their_speaker_count(self):
        cases = {
            "一位蓝眼睛的观众": False,
            "两位蓝眼睛的观众": True,
            "一位蓝眼睛的观众的孩子": False,
            "两位刚刚退休的警察": True,
            "两位刚刚退休的警察的女儿": False,
            "这对双胞胎姐妹": True,
            "这对双胞胎姐妹的父亲": False,
            "二人の妹である美咲": False,
            "二人の娘である花子": False,
            "三人の息子である太郎": False,
            "二人の姉である春子": False,
            "三人の兄である太郎": False,
            "三人の弟である次郎": False,
            "二人の子である太郎": False,
            "二人の子供である花子": False,
            "二人の友達である光": False,
            "二人の娘である花子たち": True,
            "二人の娘である花子と春子": True,
            "二人の娘": True,
            "二人の妹": True,
            "二人の兄": True,
            "ふたりの母親です": False,
            "太郎と話していた男。": False,
            "太郎と話していた男たち。": True,
            "太郎と花子。": True,
            "Dupont, boucher et poète": False,
            "Dupont, Anne et Pierre": True,
            "Dupont, Anne et Boucher": True,
            "Dupont, Boucher et Anne": True,
            "boucher et poète": True,
            "温柔、体贴的妻子": False,
            "严肃、认真的老师": False,
            "高大、威猛的将军": False,
            "两位高大、威猛的将军": True,
            "沉默、冷酷的杀手": False,
            "白发、长须的老人": False,
            "胖胖的、和气的老板": False,
            "贪婪、狡猾的商人": False,
            "将军、威猛的士兵": True,
            "张莉、认真的老师": True,
            "一位又高又瘦的观众": False,
            "两位又高又瘦的观众": True,
            "一位又一位又一位的观众": True,
            "一位又两位又三位的观众": True,
            "两位又高又瘦的记者的女儿": False,
            "两位温柔、体贴的妻子": True,
            "穿红裙、戴帽子的女人": False,
            "两个穿红裙的女孩": True,
            "高个子、长头发的男人": False,
            "那对门邻居": False,
            "那对夫妇": True,
            "若く、美しい女": False,
            "優しくて、美しい女性": False,
            "背の高い、痩せた男": False,
            "ガリガリ、ボロボロの男": False,
            "キラキラ、ピカピカのおじさん": False,
            "さくら、ピカピカのおじさん": True,
            "キラキラ、ピカピカの子供たち": True,
            "髪の長い、色白の少女": False,
            "若い男、美しい女": True,
            "若い、綺麗な女": False,
            "若くて、 物静かな侍": False,
            "静かで、不気味な男": False,
            "田中、綺麗な女": True,
            "物静かな侍、屈強な槍兵": True,
            "おじい、綺麗な女": True,
            "俏丽、活泼的姑娘": False,
            "小伙子、活泼的姑娘": True,
            "Le sage et bon roi": False,
            "Le nouveau et puissant roi": False,
            "Un grand et généreux roi": False,
            "Le vieil et aveugle musicien": False,
            "Une femme belle et riche": False,
            "Une infirmière calme et attentive": False,
            "Une actrice brillante et enthousiaste": False,
            "Une avocate cultivée et déterminée": False,
            "Le maire prudent et discret": False,
            "Une actrice et une danseuse brillante": True,
            "Le brave et honnête homme": False,
            "Un homme barbu et souriant": False,
            "Le méchant et rusé renard": False,
            "Une dame élégante et hautaine": False,
            "Le vieux et respectable docteur": False,
            "Une petite et charmante fille": False,
            "Un homme triste et silencieux": False,
            "Une femme grande et brune": False,
            "Le brave et le lâche": True,
            "Le brave et sa femme": True,
            "Son frère et sa sœur": True,
            "Le bon et méchant frère": True,
            "Le gentil et méchant frère": True,
            "Cette infirmière calme et attentive": False,
            "Une infirmière calme et sa collègue": True,
            "Une jeune fille blonde et timide": False,
            "Un vieil homme sale et barbu": False,
            "La fille brillante et enthousiaste du maire": False,
            "Une dame cultivée et un peu farouche": False,
            "Une grande et très aimable dame": False,
            "Une jeune et fort courageuse écuyère": False,
            "Le grand et fort roi": False,
            "La fille et Pierre du commissariat": True,
            "Le capitaine Jean et Élise de Paris": True,
            "Molière, acteur et dramaturge": False,
            "Le roi et son frère": True,
            "Le petit et grand frère": True,
            "La grande et petite sœur": True,
            "Le vieux et jeune roi": True,
            "Le sage et le roi": True,
            "Der Dichter und Denker": False,
            "Der Vater und Sohn": True,
            "Der ruhige und geduldige Arzt Müller": False,
            "Den ruhigen und geduldigen Arzt Müller": False,
            "Der verwirrte und leicht reizbare Nachbar": False,
            "Den Arzt und seinen Bruder": True,
            "Die erste und zweite Lehrerin Meyer": True,
            "Die linke und rechte Ärztin Meyer": True,
            "Ein Mann groß und hager": False,
            "Eine Frau blass und müde": False,
            "Ein Mann Müller und Schulz": True,
            "Die Mutter und Tochter Keller": True,
            "Ein alter und blinder Mann mit Hut": False,
            "Старый и мудрый король Артур": False,
            "Старый и мудрый король Артур Пендрагон": False,
            "Молодой и храбрый рыцарь сэр Альберт": False,
            "Больной и усталый врач Иван Петров": False,
            "Старший и младший брат в серых плащах": True,
            "Человек высокий и худой": False,
            "Злой и страшный серый волк": False,
            "Юрий и Григорий Орловы": True,
            "Левый и правый сосед": True,
            "Толстый и тонкий чиновник": True,
            "Толстый и лысый человек в очках": False,
            "Самый тихий и добрый человек": False,
            "Добрая и очень терпеливая женщина": False,
            "Василий и очень старый мужчина": True,
            "Больной и усталый врач из Москвы": False,
            "Иван и Пётр в очках": True,
            "1-й и единственный гость": False,
            "1-й и 2-й гости": True,
            "Дмитрий и Василий Петровы": True,
        }
        for label, is_group in cases.items():
            with self.subTest(label=label):
                self.assertIs(is_group, speaker_identity.is_group_speaker_label(label))
                self.assertIs(is_group, paul_cast_parsing._is_cast_group_or_plural_label(label))
                rows = cast_list.parse_cast_list(json.dumps(
                    [{"name": "FIXTURE PERSON", "aliases": [label]}], ensure_ascii=False,
                ))
                merged, _, _ = cast_list.merge_cast_window([], rows)
                self.assertEqual([] if is_group else [label.upper()], merged[0]["aliases"])

    def test_a_title_before_a_dot_is_not_a_second_speaker(self):
        for title, names in (("課長補佐 部長補佐 総理大臣 生徒会長 私立探偵 大学教授 捜査一課長 石川県知事 第三皇子 高校生 部長 探偵", "鈴木一郎 藤原千花 工藤俊作 田中太郎 鈴木"),
                             ("大学教授 副总经理 人民警察 著名诗人 高中生 小学生 老大爷 教授", "张爱玲 王建国 诸葛亮 上官婉儿 王伟")):
            for label in (f"{part}・{name}" for part in title.split() for name in names.split()):
                with self.subTest(label=label):
                    self.assertFalse(speaker_identity.is_group_speaker_label(label))
                    self.assertTrue(speaker_identity.is_speaker_merge_allowed(label, label.split("・")[1]))
        for label in ("松平・太郎", "相馬・花子", "朝比奈・花子", "松平・さくら", "鈴木一郎・山田商事社長",
                      "小林・直人・健", "太郎・花子・田中", "課長補佐・鈴木・一郎", "大学教授･张爱玲"):
            self.assertFalse(speaker_identity.is_group_speaker_label(label), label)
        for role in ("弟子", "売り子", "御曹司", "皇太子"):
            for name in ("鈴木一郎", "藤原千花", "田中明"):
                for label in (f"{role}・{name}", f"{name}・{role}"):
                    with self.subTest(label=label):
                        self.assertFalse(speaker_identity.is_group_speaker_label(label))
                        self.assertTrue(speaker_identity.is_speaker_merge_allowed(label, name))
        for label in ("師匠・弟子", "御曹司・売り子", "生徒会長・副会長", "坂本龍馬・近藤勇太", "王建国・李大明", "欧阳锋・诸葛亮",
                      "佐々木小次郎・宮本武蔵", "太郎・花子・次郎", "王・李", "直人・健太", "刘备・关羽",
                      "美咲・陽菜", "母・娘", "王子・姫"):
            self.assertTrue(speaker_identity.is_group_speaker_label(label), label)

    def test_a_noun_for_a_person_before_a_dot_is_a_title(self):
        # These end or start like a name: 弟子 like 花子, 上司 like 健司, 王爷 and 程序员 like 王伟 and 程蝶衣.
        for titles, names in (("王子 皇太子 弟子 息子 養子 女の子 踊り子 貴公子 農夫 配達夫 亡夫 上司 宮司 新郎 英雄 孫娘 孫弟子 馬子 曹長",
                               "鈴木一郎 太郎 花子 健司"),
                              ("丈夫 妻子 儿子 弟子 公子 大夫 农夫 未婚夫 新郎 太太 老太太 王爷 王妃 孙女 马夫 程序员 董事长 史学家 武状元 "
                               "金店主 石油工 高材生 林务员 黄衣人 关系人 叫花子", "李小明 王伟 张爱玲 周树人 欧阳锋")):
            for title in titles.split():
                for name in names.split():
                    with self.subTest(title=title, name=name):
                        label = f"{title}・{name}"
                        self.assertFalse(speaker_identity.is_group_speaker_label(label))
                        self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(label))
                        self.assertTrue(speaker_identity.is_speaker_merge_allowed(label, name))
        for pair in ("花子・美智子", "和夫・健司", "次郎・健太郎", "王伟・李娜", "李夫人・王大人", "陈大夫・张队长", "陈太太・李太太",
                     "孙悟空・李小明", "周树人・李小明", "崔磊・贺宁", "程蝶衣・王小明", "徹子・総司", "和夫・信夫",
                     "李老师・王医生", "李师师・黄药师", "上司・部下", "新郎・新婦", "丈夫・妻子", "未婚夫・未婚妻"):
            self.assertTrue(speaker_identity.is_group_speaker_label(pair), pair)

    def test_a_dot_joins_two_people_only_when_neither_word_has_a_second_reading(self):
        # のり子 and 隼人 end like 踊り子 and 商人. 元夫 and 长子 end like 和夫 and 花子.
        for titles, names in (("母 姉 妹 娘 父 兄 弟子 部下 新婦 王女 看護師 漫画家 隊長 国王 騎士 剣士 弁護士 作家", "のり子 まり子 ゆり子 さえ子 隼人 健人 和人 雅士 桐谷健人 孫子"),
                              ("元夫 情夫 寡夫 兄弟子 愛弟子 婿養子 末息子 長子 嗣子 世子 王太子 英雄 曾祖母 伊達男 好男子 与太郎 後妻", "太郎 花子 健司 鈴木一郎 さくら のり子"),
                              ("长子 次子 私生子 大儿子 小舅子 孩子 老头子 瘦子 厨子 探子 才子 世子 孝子 民夫 枭雄 员外郎 马匪 马仔 黄牛 胡商 老师 父亲", "李小明 张三 赵云 欧阳锋 马丁")):
            for label in (f"{title}・{name}" for title in titles.split() for name in names.split()):
                with self.subTest(label=label):
                    self.assertFalse(speaker_identity.is_group_speaker_label(label))
                    self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(label))
                    self.assertTrue(speaker_identity.is_speaker_merge_allowed(label, label.split("・")[1]))
        for label in ("作家・詩人", "俳優・歌手", "お母さん・花子さん", "お姉さん・ゆり子さん", "店長さん・佐藤さん", "佐治・太郎", "永里・花子", "許嫁・千夏"):
            self.assertFalse(speaker_identity.is_group_speaker_label(label), label)
        for label in ("まり子・えり子", "真理子・ゆり子", "花子・のり子", "慎之介・龍之介", "裕子・恵美子", "お父さん・お母さん",
                      "兄・妹", "姉・弟", "姉・妹", "夫・妻", "老师・学生", "大介・直人", "和人・明日奈", "许仙・陈小青",
                      "老太太・老头子", "老太太・老婆子", "老头・老太太", "老太婆・老頭子", "生徒会長・副会長", "刘德华・张三",
                      "老太太・太太", "姨太太・太太", "太太・老太太", "英雄・部下", "大夫・农夫", "老奶奶・老爷爷"):
            self.assertTrue(speaker_identity.is_group_speaker_label(label), label)
        for role in ("老头子", "老婆子", "老头", "老太婆", "老太太"):
            self.assertFalse(speaker_identity.is_group_speaker_label(role + "・王建国"), role)

    def test_listed_descriptions_need_a_person_in_the_list_to_be_a_group(self):
        for label in ("优雅、高贵的夫人", "阴险、狠毒的太监", "美丽、迷人的公主", "修长、陌生的旅人", "一位倔强、刻薄的老妇人", "老实、本分的农民",
                      "清秀、文静的女学生", "陰気な、痩せた男", "明るく、元気な少女", "白い髪の、背の低い老人", "古びた、黒い帽子の紳士",
                      "高挑、纤长的模特", "Un homme prudent et très attentif", "Ein Arzt geduldig und streng",
                      "Un juge intègre et sévère", "Le gros et jovial aubergiste", "Le brave et vaillant chevalier",
                      "Un homme nerveux et maladif", "Le sombre et mystérieux étranger", "Un soldat fatigué et blessé", "La douce et patiente nourrice"):
            self.assertFalse(speaker_identity.is_group_speaker_label(label), label)
            self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(label), label)
        for label in ("张三、李四的妻子", "老师、学生的父亲", "老王、小李的朋友", "一个士兵、两个农民的孩子", "猎人、船长的女儿", "严肃的老师、认真的学生",
                      "两个年轻、勇敢的士兵", "两位清秀、文静的女学生", "若い男、老人", "弟、優しい姉", "あおい、綺麗な女", "太郎、背の高い男",
                      "Une actrice et danseuse célèbre", "Умный и глупый брат царя", "Дмитрий и Василий в длинных пальто",
                      "田中あおい、綺麗な女", "Die Tante und die Tochter", "Le chef et Paul Martin", "Le chef et deux garçons",
                      "Le docteur André et José", "La tante Rose et Marie", "Le capitaine Dupont et Durand"):
            self.assertTrue(speaker_identity.is_group_speaker_label(label), label)

    def test_bare_roles_pair_with_roles_but_can_introduce_a_name(self):
        for label in ("部長・課長", "社長・部長", "医者・看護師", "店長・医者", "课长・部长", "局长・处长",
                      "部長さん・課長さん", "王・王妃", "王・李", "村民甲・村民乙", "我的同桌、隔壁的邻居"):
            with self.subTest(label=label):
                self.assertTrue(speaker_identity.is_group_speaker_label(label))
                self.assertTrue(paul_cast_parsing._is_cast_group_or_plural_label(label))
                self.assertFalse(speaker_identity.is_speaker_merge_allowed(label, "REI"))
        for titles, names in (("部長 課長 社長 医者 看護師 店長", "ゆり子 健司 花子 田中一郎 王"),
                              ("课长 部长 局长 处长", "李小明 王建国 张三 王 李")):
            for title in titles.split():
                for name in names.split():
                    label = title + "・" + name
                    self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(label), label)
                    self.assertTrue(speaker_identity.is_speaker_merge_allowed(label, name), label)
        for label in ("园丁・佐藤さん", "马丁・田中さん"):
            self.assertFalse(speaker_identity.is_group_speaker_label(label), label)

    def test_a_joining_word_inside_a_description_does_not_add_a_speaker(self):
        for label in (
                # What one person wears or holds.
                "Der Mann mit Hut und Mantel", "Der Mann mit dem Koffer und dem Schirm", "L'homme en manteau et chapeau",
                "Die Frau in Mantel und Stiefeln",
                "La femme en robe et chapeau noirs",
                "Женщина в плаще и маске", "Старик с бородой и тростью",
                "L'enfant sans père et mère", "Солдат без шапки и сапог", "Der Hüter von Recht und Ordnung",
                "Mann groß und schlank", "Officier sévère et froid", "陽気、大柄な船乗り",
                "厳しくも、優しい先生", "怖くも、憎めない男",
                # Adjectives without an article, or in a list of three.
                "Homme grand et mince", "Jeune et belle femme", "Vieil homme sage et prudent", "Junger und schöner Mann",
                "Große und schlanke Frau", "Ein großer, schlanker und blonder Mann", "Un jeune, beau et riche marquis",
                "Высокий, худой и бледный юноша", "Один старый и мудрый монах",
                "Une femme calme et souriante aux cheveux gris", "Un homme vieux et fatigué au visage pâle",
                "Une jeune femme brune et élégante à lunettes",
                # The parents or friends of one person.
                "Der Sohn von Hans und Grete", "Le fils de Jean et Marie", "La hija de Juan y María", "Сын Ивана и Марии",
                "Дочь короля и королевы", "Der Sohn des Königs und der Königin",
                "Cinq-Mars", "热情、好客的主人", "思想落后、顽固的老头", "马虎、粗心的学生",
                "冷静、沈着な刑事", "よく笑う、明るい娘"):
            for spelling in (label, label.upper()):
                with self.subTest(label=spelling):
                    self.assertFalse(speaker_identity.is_group_speaker_label(spelling))
                    self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(spelling))
        for label in (
                "Der Mann mit Hut und die Frau", "Der Mann mit Hut und Frau Meyer", "L'homme au chapeau et la femme",
                "Un homme en noir et une femme en blanc", "Мужчина в шляпе и женщина в очках", "Женщина в плаще и Иван",
                "Человек в маске и две девушки", "Женщина в шляпе и Сергей", "Старик с палкой и его внук",
                "Homme et femme", "Homme et jeune femme", "Vieil homme et enfant", "Alter und junger Mann", "Werner und Peter Meyer",
                "Hans, Werner und Peter", "Anne, Paul et Marie", "Дмитрий, Юрий и Василий Петров", "Царь Иван и Мария",
                "Сестра Анна и Мария", "L'homme au chapeau et Madame Morrel",
                "Дети Ивана и Марии", "Les fils de Jean et Marie", "Der Sohn des Königs und der Wirt", "Los hijos de Juan y María",
                "Die Frau in Rot und ein Kind", "Graf von Bonn und Ritter", "Der Mann mit Hut und Peter",
                "Peter und Werner Mann", "Der Wirt mit der Narbe und Hauptmann Weber",
                "客人、热情的主人", "Les femmes grandes et minces", "Die Männer mit Hut und Mantel",
                "厳しくも、優しい先生たち", "二人の厳しくも、優しい先生", "厳しい先生、優しい先生",
                "Les femmes calmes et souriantes aux cheveux gris", "Une femme calme et sa sœur aux cheveux gris",
                "Une femme calme et Marie aux cheveux gris",
                "张三、马虎的学生", "老师、好客的主人", "田中、陽気な男", "弟、歌う姉"):
            for spelling in (label, label.upper()):
                with self.subTest(label=spelling):
                    self.assertTrue(speaker_identity.is_group_speaker_label(spelling))
                    self.assertTrue(paul_cast_parsing._is_cast_group_or_plural_label(spelling))

    def test_a_description_keeps_its_speaker_with_other_articles_and_nouns(self):
        for label in (
                "L'homme grand et mince", "L\u2019homme sévère et froid", "L'étrange et belle dame", "L'inconnu pâle et silencieux",
                "L'homme heureux et très puissant", "Soldat grand et mince", "Le chien de Jean et Marie",
                "Dieser große und starke Mann", "Jene alte und kluge Frau", "Großer und starker Wächter",
                "Der Großvater von Hans und Grete", "Die Schwiegermutter von Paul und Lisa", "Der Lehrer von Max und Moritz",
                "Die Lehrerin von Max und Moritz", "Der Mann mit Hut und langem Mantel", "Der Mann mit rotem Bart und blauen Augen",
                "Человек без имени и лица", "Незнакомец без шляпы и зонта"):
            for spelling in (label, label.upper()):
                with self.subTest(label=spelling):
                    self.assertFalse(speaker_identity.is_group_speaker_label(spelling))
                    self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(spelling))
        for label in (
                "L'homme et la femme", "L'homme et sa femme", "L'homme et jeune femme", "L'oncle Paul et Pierre", "L'un et l'autre",
                "Le marin Lucien et Odile dans la cour",
                "Frau Müller und Tochter", "Herr Schmidt und Sohn", "König Ludwig und Königin", "Frau Krause und Kinder",
                "Der Mann mit Hut und Bettler", "Der Mann mit rotem Bart und Peter Weber", "Fischer und Walter Krause",
                "Die Kinder von Paul und Lisa", "Die Freundinnen von Paul und Lisa", "Der Graf von Bonn und Ritter",
                "Der Wirt von Bonn und Bettler", "Die Hunde von Hans und Grete"):
            for spelling in (label, label.upper()):
                with self.subTest(label=spelling):
                    self.assertTrue(speaker_identity.is_group_speaker_label(spelling))
                    self.assertTrue(paul_cast_parsing._is_cast_group_or_plural_label(spelling))

    def test_joined_adjectives_that_name_two_people_stay_a_group(self):
        for label in ("Старший и младший брат", "Старшая и младшая сестра", "Молодой и старый солдат", "Дмитрий и Василий Петровы", "Евгений и Аркадий Стругацкие", "Рая и Тая Ивановы",
                      "Die Mutter und Tochter Keller", "Der Vater und Bruder Karls", "Die kleine und große Schwester", "Le petit et grand frère"):
            self.assertTrue(speaker_identity.is_group_speaker_label(label), label)

    def test_accents_do_not_split_one_group(self):
        for plain, accented in (("LES ELEVES", "LES ÉLÈVES"), ("LE CHOEUR", "LE CHŒUR"), ("LOS NINOS", "LOS NIÑOS"), ("DIE BRUDER", "DIE BRÜDER")):
            self.assertTrue(speaker_identity.is_speaker_merge_allowed(plain, accented), plain)
            self.assertEqual({plain: accented}, speaker_identity.get_saveable_alias_graph({plain: accented}))
            self.assertFalse(speaker_identity.is_speaker_merge_allowed(accented, "MARIE"), accented)
        self.assertFalse(speaker_identity.is_speaker_merge_allowed("LES ÉLÈVES", "LES-ELEVES"))
        self.assertFalse(speaker_identity.is_speaker_merge_allowed("カ＆カ", "ガ＆ガ"))

    def test_a_choir_spelling_does_not_count_as_another_person(self):
        row = {"name": "LE CHŒUR", "aliases": ["LE CHOEUR", "MARA", "LES GARDES"]}
        reply = cast_list.parse_cast_list(json.dumps([row], ensure_ascii=False))
        named, described, _ = paul_cast_identity._get_reply_rows(reply, [], [], {}, "Le chœur et le choeur.")
        self.assertEqual([], described)
        merged, dropped, _ = cast_list.merge_cast_window([], named)
        self.assertEqual([{"name": "LE CHŒUR", "aliases": ["LE CHOEUR"]}], merged)
        self.assertEqual({"MARA", "LES GARDES"}, {alias for alias, _, _ in dropped})
        self.assertEqual((merged, dropped, frozenset()), cast_list.merge_cast_window(merged, named))

        other = {"name": "LE CHOEUR", "aliases": []}
        conflict, dropped, contested, _, _ = paul_cast_parts._resolve_cast_window([other], named, frozenset())
        self.assertEqual([other, {"name": "LE CHŒUR", "aliases": []}], conflict)
        self.assertIn(("LE CHOEUR", "LE CHŒUR", "it is another character's name"), dropped)
        self.assertEqual((conflict, dropped, contested), cast_list.merge_cast_window([other], named))

        row["aliases"].append("LEO")
        _, _, _, refusal, _ = paul_cast_parts._resolve_cast_window([], [row], frozenset())
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal)

    def test_a_dot_needs_evidence_for_two_speakers(self):
        for dot in ("・", "･"):
            for family in ("小林", "織田", "藤原", "石川", "島崎", "遠藤", "毛利", "佐々木", "高橋", "田中", "木之本", "金子"):
                for given in ("直人", "信長", "道長", "周作", "啄木", "小五郎", "英樹", "花子", "さくら", "みゆき"):
                    label = family + dot + given
                    with self.subTest(label=label):
                        self.assertFalse(speaker_identity.has_group_speaker_separator(label))
                        self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(label))
            for pair in ("太郎・花子", "田中太郎・佐藤花子", "村人A・村人B", "勇者・魔王", "清水・三浦",
                         "张三・李四", "赵云・刘备", "花子・さくら", "田中さん・山田さん", "小林・藤原",
                         "春樹くん・美咲さん", "織田信長・豊臣秀吉", "男・女"):
                label = pair.replace("・", dot)
                with self.subTest(label=label):
                    self.assertTrue(speaker_identity.has_group_speaker_separator(label))
                    self.assertTrue(paul_cast_parsing._is_cast_group_or_plural_label(label))

    def test_long_multilingual_labels_finish_quickly(self):
        started = time.perf_counter()
        long_cjk = "林" * 20_000
        long_katakana = "ノラ・" * 5_000 + "ベルク"
        long_eu = "der alte Mann " * 2_000
        self.assertIs(False, speaker_identity.is_group_speaker_label(long_cjk))
        self.assertIs(False, speaker_identity.is_group_speaker_label("和尚" * 10_000))
        self.assertIs(True, speaker_identity.is_group_speaker_label(long_cjk + "们"))
        self.assertIs(False, speaker_identity.is_group_speaker_label(long_katakana))
        self.assertIs(False, speaker_identity.is_group_speaker_label(long_eu))
        self.assertIs(True, speaker_identity.is_group_speaker_label(long_eu + " und Peter"))
        self.assertLess(time.perf_counter() - started, 5.0)

    def test_japanese_honorifics_mixed_katakana_and_surnames_4340(self):
        # Positive cases: honorifics (including kana), mixed kanji+katakana names, and common surnames (#4340).
        blocked = (
            ("佐藤先輩・鈴木先輩", "佐藤"),
            ("高橋先生・田中先生", "高橋"),
            ("佐藤殿・田中殿", "佐藤"),
            ("田中メメ・田中蓮", "田中"),
            ("佐藤・田中", "佐藤"),
            ("佐藤さん・田中さん", "佐藤"),
            ("佐藤せんぱい・鈴木せんぱい", "佐藤"),
            ("高橋せんせい・田中せんせい", "高橋"),
            ("佐藤先輩・鈴木さん", "佐藤"),
            ("高橋先生・田中さん", "高橋"),
            ("佐藤殿・田中様", "佐藤"),
            ("佐藤先輩・田中君", "佐藤"),
            ("あかり先輩・みさき先輩", "あかり"),
            ("あかりせんぱい・みさきせんぱい", "あかり"),
            ("アリス先輩・ボブ先輩", "アリス"),
            ("アリスせんぱい・ボブせんぱい", "アリス"),
            ("アリス先生・ボブ先生", "アリス"),
            ("アリス殿・ボブ殿", "アリス"),
            ("アリスさん・ボブさん", "アリス"),
            ("佐藤先輩・アリス先輩", "佐藤"),
            ("佐藤せんぱいと鈴木せんぱい", "佐藤"),
            ("高橋せんせいと田中せんせい", "高橋"),
            ("あかり先輩とみさき先輩", "あかり"),
            ("みなとせんぱいとみさとせんせい", "みなと"),
            ("佐藤先輩と鈴木さん", "佐藤"),
            ("花子先生と太郎くん", "花子"),
            ("佐藤殿と田中殿", "佐藤"),
            ("田中メメ・佐藤ハナ", "田中メメ"),
            ("田中メメ・佐藤太郎", "田中メメ"),
            ("山田ジョン・鈴木メアリー", "山田ジョン"),
            ("中村・松村", "中村"),
            ("平田・増田", "増田"),
            ("松村・木村", "木村"),
            ("高田・田村", "高田"),
            ("野村・吉村", "野村"),
            ("川口・谷口", "川口"),
            ("北川・吉川", "北川"),
            ("久保田・大久保", "久保田"),
            ("久保田メメ・大久保ハナ", "久保田"),
            ("先生・生徒", "先生"),
            ("王先生・李先生", "王先生"),
            ("张先生・王先生", "王先生"),
            ("王先輩・佐藤先輩", "王先輩"),
            ("王さん・李さん", "王さん"),
            ("太郎と美つ子先生", "太郎"),
            ("太郎と美つ子先輩", "太郎"),
            ("太郎と美つ子殿", "太郎"),
        )
        for label, alias in blocked:
            with self.subTest(blocked=label):
                self.assertIs(True, speaker_identity.is_group_speaker_label(label))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(label))
                with self.assertRaises(ValueError):
                    three_pass_generate.get_cast_from_data(
                        [{"name": label, "aliases": [alias]}], saved=False,
                    )
                with self.assertRaises(ValueError):
                    three_pass_generate.get_cast_from_data(
                        [{"name": alias, "aliases": [label]}], saved=False,
                    )

        # Negative cases: single speakers, foreign names, titles, bare honorifics, and relative clauses.
        allowed = (
            "ジョン・スミス",
            "ノラ・ベルク",
            "ジョン・H・ワトソン",
            "ジョン・スミスさん",
            "ジョン・スミス先輩",
            "メアリー・アン・エヴァンス先生",
            "サン・テグジュペリ",
            "怪盗アルセーヌ・ルパン",
            "佐藤・メメ",
            "メメ・田中",
            "田中・ジョン",
            "田中メメ・スミス",
            "田中メメ・佐藤",
            "佐藤・田中メメ",
            "アリス先輩・ボブ",
            "アリス・ボブさん",
            "アリス先輩・山田太郎",
            "カレン・ちゃん",
            "あかり・せんせい",
            "田中・先生",
            "田中・先輩",
            "田中・殿",
            "課長・田中先生",
            "部長・佐藤先輩",
            "部長・田中メメ",
            "課長補佐・鈴木",
            "課長補佐・田中メメ",
            "佐藤先生・鈴木",
            "佐藤先輩・花子",
            "先生・花子さん",
            "先輩・太郎さん",
            "お母さん・花子先輩",
            "お母さん・花子さん",
            "佐藤・花子",
            "松村・太郎",
            "平田・花子",
            "宮沢・賢治",
            "川端・康成",
            "与謝野・晶子",
            "芥川・龍之介",
            "白石・しのぶ",
            "田中ノ・佐藤ノ",
            "田中ヶ丘・佐藤ヶ丘",
            "田中ヶノ・佐藤ヶノ",
            "佐藤メメ・H",
            "佐藤さん・H",
            "A・B",
            "王先生・王",
            "王先生・先生",
            "王様・李様",
            "神殿・姫",
            "神殿・少女",
            "王殿・公主",
            "奥殿・女",
            "宮殿・佐藤殿",
            "御殿・織田殿",
            "宮殿・御殿",
            "貴殿・佐藤殿",
            "高殿ともこさん",
            "高殿ともこ先輩",
            "さんと花子さん",
            "佐藤ともこせんせい",
            "みさとせんぱい",
            "たかとせんせい",
            "佐藤殿ともこ",
            "佐藤せんぱいと話した男",
            "高橋先生と呼ばれた男",
            "花子と話していた鈴木せんせい",
            "花子と話していた佐藤せんぱい",
            "花子と話していた先生",
            "花子と話していた先輩",
            "花子と話していたせんせい",
            "花子と話していたせんぱい",
            "花子と話していた殿",
            "太郎と喧嘩した先生",
            "原田と呼ばれた先輩",
            "犬と暮らす先生",
            "佐藤先生",
            "田中先輩",
            "織田殿",
            "先生",
            "先輩",
            "殿",
            "作家・詩人",
            "俳優・歌手",
        )
        for label in allowed:
            with self.subTest(allowed=label):
                self.assertIs(False, speaker_identity.is_group_speaker_label(label))
                self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(label))
                loaded = three_pass_generate.get_cast_from_data(
                    [{"name": label, "aliases": ["ALIAS"]}], saved=False,
                )
                self.assertEqual([label.upper()], loaded["names"])


if __name__ == "__main__":
    unittest.main()
