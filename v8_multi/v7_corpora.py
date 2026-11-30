"""Character sets and multi-character phrase corpora for CJK, Arabic, and Calligraphy V7 training."""
import unicodedata

# Tiered CJK ideographs by stroke density so single/multi-scale crops balance sparse & dense strokes
CJK_SIMPLE = list(dict.fromkeys(
    '一二三四五六七八九十人大小中上下左右山水火木金土日月口手心门开书长天风云雨花草虫鱼马牛羊车舟刀力工才万千百元公文王玉石田目耳足见贝'
))

CJK_MEDIUM = list(dict.fromkeys(
    '中国文字设计矢量印刷排版包装商标字体图形边缘平滑清晰标准测试样本咖啡奶茶食品饮料新鲜美味快乐幸福品牌质量传统现代东方美学茶香'
    '烘焙风味经典天然手工制作精品礼盒红绿青白黑黄金银铜铁'
))

CJK_DENSE = list(dict.fromkeys(
    '龍鬱繁體藝術書法圖案邊緣輪廓精細印刷品質檢驗標準樣本餐廳廚房醬油醋糖鹽雞鴨鵝蟹蝦麵飯餅乾蛋糕茶葉廳灣寶慶壽福祿禧慶'
    '鶴龜麟鳳璽疆囊鑿鑲靉靈響顯願顧類顏題額風飛食首香馬骨高鬼魚鳥鹿麥麻黃黍黑鼓鼠鼻齊齒龍龜'
))

CJK_PHRASES = [
    '中国书法', '矢量图形', '印刷包装', '传统艺术', '汉字设计',
    '高品质食品', '天然有机茶', '经典老字号', '中华美食', '龙凤呈祥',
    '福寿康宁', '厚德载物', '精益求精', '美味佳肴', '咖啡烘焙',
    '藝術書法', '精緻包裝', '龍騰虎躍', '萬事如意', '百年傳承',
    '東方美學', '匠心手作', '茶道清香', '御膳房', '金玉滿堂',
]

ARABIC_WORDS = [
    'السلام', 'عليكم', 'العربية', 'الخط', 'العربي', 'تصميم', 'شعار',
    'طباعة', 'فاخرة', 'جودة', 'عالية', 'مقهى', 'القهوة', 'مطعم',
    'الشرق', 'حلويات', 'لا', 'الإسلام', 'القاهرة', 'بغداد', 'دمشق',
    'نستعليق', 'رقعة', 'كوفي', 'أهلاً', 'وسهلاً', 'شكراً', 'جزيلاً',
    'جميل', 'فنون', 'كتاب', 'مكتبة', 'ذهب', 'فضة', 'تراث', 'حضارة',
    'نور', 'شمس', 'قمر', 'زهرة', 'حديقة', 'نسيم', 'بحر', 'صحراء',
    'مُحَمَّدٌ', 'كِتَابٌ', 'مَدْرَسَةٌ', 'جَمِيلَةٌ', 'عَرَبِيَّةٌ', 'بِسْمِ', 'اللَّهِ',
    'الْرَّحْمَنِ', 'الْرَّحِيمِ', 'فَنُّ', 'الْخَطِّ', 'الشَّاي', 'العَسَل',
    'کتابخانه', 'خوشنویسی', 'محبت', 'فارسی', 'گلستان', 'بهار',
]

ARABIC_PHRASES = [
    'السلام عليكم',
    'بسم الله الرحمن الرحيم',
    'فن الخط العربي',
    'تصميم الشعارات',
    'جودة عالية جدا',
    'القهوة العربية الأصيلة',
    'حلويات شرقية فاخرة',
    'أهلاً وسهلاً بكم',
    'خط الرقعة الجميل',
    'الخط الكوفي الهندسي',
    'خوشنویسی نستعلیق',
    'مكتبة التراث العربي',
]

LATIN_CALLIG_WORDS = [
    'Thư Pháp', 'Việt Nam', 'Tâm An', 'Phúc Lộc Thọ', 'Bình Yên',
    'Trà Đạo', 'Cà Phê', 'Nghệ Thuật', 'Gia Đình', 'Hạnh Phúc',
    'Xuân Sang', 'Tết Sum Vầy', 'Đặc Sản', 'Thủ Công', 'Mỹ Nghệ',
    'Hương Vị', 'Truyền Thống', 'Quốc Bảo', 'Tinh Hoa', 'An Khang',
    'Artisan', 'Signature', 'Handcrafted', 'Calligraphy', 'Flourish',
    'Vintage', 'Elegance', 'Heritage', 'Roastery', 'Boutique',
    'Đất Việt', 'Sài Gòn', 'Hà Nội', 'Huế Xưa', 'Mộc Mạc',
]


def vietnamese_calligraphy_chars():
    chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789&'
    for base in 'aăâeêioôơuưyAĂÂEÊIOÔƠUƯY':
        for mark in ('', '\u0300', '\u0301', '\u0309', '\u0303', '\u0323'):
            chars += unicodedata.normalize('NFC', base + mark)
    return list(dict.fromkeys(chars + 'đĐ'))
