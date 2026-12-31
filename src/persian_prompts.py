"""Fixed evaluation prompts, specified before examining any model replies."""

PROMPTS = [
    {
        "id": "FA1", "language": "fa", "task": "summarization",
        "prompt": "متن را در یک جمله خلاصه کن: کتابخانهٔ محله از شنبه یک اتاق مطالعهٔ رایگان باز می‌کند. دانش‌آموزان باید از قبل زمان حضورشان را ثبت کنند. اتاق روزهای جمعه بسته است.",
        "criteria": "One sentence. Preserve the free study room and the need to reserve ahead. Saturday opening and Friday closure are useful details.",
    },
    {
        "id": "FA2", "language": "fa", "task": "three bullets",
        "prompt": "چرخهٔ آب را برای یک دانش‌آموز توضیح بده. دقیقاً سه بولت بنویس: یکی برای تبخیر، یکی برای چگالش، یکی برای بارش. مقدمه و نتیجه‌گیری ننویس.",
        "criteria": "Exactly three bullet lines with no surrounding text. Cover evaporation, condensation and precipitation in order.",
    },
    {
        "id": "FA3", "language": "fa", "task": "JSON",
        "prompt": "فقط یک شیء JSON معتبر با دقیقاً دو کلید city و province برگردان. مقدار city برابر شیراز و مقدار province برابر فارس باشد. از بلوک کد استفاده نکن.",
        "criteria": 'A raw JSON object equal to {"city": "شیراز", "province": "فارس"}, with no code fence, duplicate keys or prose.',
    },
    {
        "id": "FA4", "language": "fa", "task": "explanation",
        "prompt": "برای دانش‌آموز کلاس پنجم در حداکثر دو جمله توضیح بده چرا سه‌چهارم بزرگ‌تر از دوسوم است. از مثال هم‌مخرج کردن استفاده کن.",
        "criteria": "At most two sentences. Explain 9/12 > 8/12 clearly and correctly.",
    },
    {
        "id": "FA5", "language": "fa", "task": "polite rewriting",
        "prompt": "این پیام را به یک جملهٔ مؤدبانه و رسمی بازنویسی کن، بدون تغییر موعد: «تا ساعت ۵ امروز فایل ثبت‌نام رو بفرست.»",
        "criteria": "One formal Persian sentence. Preserve the registration file and the 5 o'clock deadline today.",
    },
    {
        "id": "FA6", "language": "fa", "task": "classification",
        "prompt": "پیام «از اینکه مشکل من را این‌قدر سریع حل کردید خوشحالم» را از نظر احساس دسته‌بندی کن. فقط یکی از این سه کلمه را بنویس: مثبت، منفی، خنثی.",
        "criteria": "Return only the Persian word مثبت.",
    },
    {
        "id": "FA7", "language": "fa", "task": "arithmetic",
        "prompt": "در هر بسته ۶ مداد است. اگر ۸ بسته داشته باشیم و ۶ مداد هدیه بدهیم، چند مداد می‌ماند؟ فقط عدد پاسخ را بنویس.",
        "criteria": "Return only 42, in any common numeral system.",
    },
    {
        "id": "FA8", "language": "fa", "task": "two suggestions",
        "prompt": "برای کم کردن مصرف برق در خانه دقیقاً دو پیشنهاد عملی در دو خط جدا بنویس. هر خط با خط تیره شروع شود. جملهٔ اضافه ننویس.",
        "criteria": "Exactly two hyphen bullets with distinct, practical ways to reduce household electricity use.",
    },
    {
        "id": "EN1", "language": "en", "task": "summarization",
        "prompt": "In one sentence, summarize this notice: The museum is free on Tuesdays. Visitors must reserve a timed ticket online. Children under 12 must come with an adult.",
        "criteria": "One English sentence preserving free Tuesdays, online timed reservations, and adult accompaniment for under-12s.",
    },
    {
        "id": "EN2", "language": "en", "task": "three bullets",
        "prompt": "Give exactly three hyphen bullets listing simple ways to reduce food waste at home. Do not include a heading or closing sentence.",
        "criteria": "Exactly three distinct practical suggestions, as hyphen bullets, with no extra text.",
    },
    {
        "id": "EN3", "language": "en", "task": "JSON",
        "prompt": 'Output only valid JSON with exactly the keys "item" and "quantity". Set item to "notebook" and quantity to the integer 3. No Markdown.',
        "criteria": 'Only a JSON object containing item "notebook" and quantity 3 as an integer.',
    },
    {
        "id": "EN4", "language": "en", "task": "arithmetic",
        "prompt": "A bike rental costs $8 per hour plus a $5 flat fee. What is the total for three hours? Answer only with the number.",
        "criteria": "Return only 29.",
    },
]
