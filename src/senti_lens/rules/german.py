"""German expressions for the writer's decision, factual description and attribution."""

_DE_OBJECT = r"(?:(?:es|ihn|sie|das|diese[snmr]?|dieses|diesem|den|die|diesen|dem)\s+)?"
_DE_ACTION = r"(?:kaufen|verwenden|nutzen|bestellen|wählen|nehmen|buchen|besuchen|lesen|ansehen|ausprobieren)"
_DE_NOUN = r"(?:Film|Roman|Buch|Kamera|Fahrrad|Gerät|App|Produkt|Hotel|Restaurant|Kurs|Vorschlag|Plan|Modell|Angebot|Dienst|Tasche|Lautsprecher|Kopfhörer)"
_DE_ADJECTIVE = r"(?:gut|toll|großartig|grossartig|ausgezeichnet|hervorragend|gelungen|empfehlenswert|verlässlich|zuverlässig|praktisch|hilfreich|überzeugend|nützlich|geeignet)"

_DE_NUMBER = r"(?:\d+(?:[.,]\d+)?|(?:ein(?:s|e[snmr]?)?|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|(?:drei|vier|fünf|sech|sieb|acht|neun)zehn|(?:[a-zäöüß]{2,12}und)?(?:zwanzig|dreißig|vierzig|fünfzig|sechzig|siebzig|achtzig|neunzig)|[a-zäöüß]{0,10}(?:hundert|tausend)))"
_DE_UNIT = r"(?:Liter[n]?|Meter[n]?|Kilometer[n]?|Kilo(?:gramm)?|Milliliter[n]?|Euro|Uhr|Stunden?|Minuten?|Tage[n]?|Wochen?|Monate[n]?|Plätze[n]?|Seiten?|Stücke[n]?|Abschnitte[n]?|Fächer[n]?|Räume[n]?|Reihen?|Etagen?|Teile[n]?)"
_DE_OBJECT_PHRASE = r"(?:(?!(?:nicht|nie|kein\w*|kaum|lieber|ohne|nur|statt|andere\w*)\b)[\w-]+\s+){0,6}"
_DE_CHOICE = r"\b(?:ich (?:würde|werde)|(?:würde|werde) ich|wir (?:würden|werden)|(?:würden|werden) wir)\s+"
_DE_BUY = r"^\s*(?:bitte\s+)?(?:kauf(?:e|t|en Sie)?|bestell(?:e|t|en Sie)?)\b"

DE = {
    "signal": (
        r"\b(?:ich|wir|diesen?|dieses|diesem|dieser|einen?|würde[nst]*|kannst|können|findest|hältst|"
        r"empfehl\w*|empfiehl\w*|kauf(?:e|t|en)?|auf den Markt|nicht|schlecht|gefällt|lohnt|laut|zuerst|ist|sind|hat|enthält|kostet|schreib\w*)\b|[äöüß]"
    ),
    "positive": (
        rf"{_DE_BUY}|{_DE_CHOICE}{_DE_OBJECT_PHRASE}(?:kaufen|bestellen|nehmen|wählen|buchen|anschaffen)\b|"
        r"\b(?:ich kaufe|ich bestelle|ich buche|ich nehme (?:es|ihn|sie)|ich entscheide mich für|ich habe mich für\b[^.,;!?]{1,30}\bentschieden)\b|"
        rf"\b(?:ich würde|würde ich|wir würden|würden wir)\s+{_DE_OBJECT_PHRASE}(?:wieder(?:nehmen|kommen|holen)|(?:wieder|erneut|noch einmal)\s+{_DE_ACTION}|behalten|unterstützen|befürworten|vermissen)\b|"
        r"\b(?:ich befürworte|ich unterstütze|ich bin (?:sehr |ganz )?dafür|meine erste Wahl|für mich (?:die )?erste Wahl)\b|"
        r"\b(?:nehme ich|ich nehme)\b[^.!?;,\n]{0,30}\b(?:wieder|erneut|gern[e]?) mit\b|"
        r"\bkommt\b[^.!?;,\n]{0,25}\b(?:wieder|erneut) mit\b|"
        r"\b(?:(?:weiter)?empfehle[n]?|empfehlenswert|kaufenswert|lesenswert|sehenswert|lohnenswert)\b|\blohnt sich\b|\bist (?:das Geld|den Preis) wert\b"
        rf"|\b(?:ich|wir)\s+(?:würde[n]?|werde[n]?)\s+{_DE_OBJECT}(?:wieder\s+|erneut\s+|jederzeit\s+|gern[e]?\s+|noch einmal\s+)*{_DE_ACTION}\b"
        r"|\b(?:bin|sind) (?:klar |eindeutig )?dafür\b|\b(?:ich stimme (?:dem |dafür )?zu|ich rate (?:dir |Ihnen )?dazu)\b"
        r"|\b(?:gute|richtige|erste) Wahl\b|\b(?:greif(?:en Sie)?|greife)\s+zu\b|\b(?:ich|wir)\s+(?:würde[n]?|werde[n]?)\s+(?:jetzt\s+)?zugreifen\b|\b(?:greife ich|greifen wir)\s+zu\b"
    ),
    "negative": (
        rf"(?:{_DE_BUY}|\bich (?:kaufe|bestelle)\b)[^.,;!?\n]{{0,40}}\b(?:nicht(?! nur)|nie|keinesfalls|kein(?:e[rsnm]?)?|auf keinen Fall)\b|"
        rf"{_DE_CHOICE}{_DE_OBJECT_PHRASE}(?:im (?:Geschäft|Laden|Regal)|auf dem Regal|stehen|liegen) lassen\b|"
        rf"\b(?:ich würde|würde ich|wir würden|würden wir)\s+{_DE_OBJECT_PHRASE}(?:streichen|aussortieren|zurückgeben|zurückschicken|ablehnen|nicht behalten)\b|"
        r"\b(?:ich befürworte|ich unterstütze)\b[^.!?;,\n]{0,38}\b(?:nicht|keinesfalls)|\bich bin\s+(?:gar\s+)?nicht\s+dafür\b|\b(?:kommt für mich (?:gar )?nicht (?:infrage|in Frage)|fällt\b[^.:!?;,\n]{0,30}\bfür (?:mich|uns) (?:weg|aus)|scheidet für (?:mich|uns) aus)\b|"
        r"\b(?:scheidet\s+(?:es |er |sie )?für (?:mich|uns)|für (?:mich|uns) scheidet\s+(?:es|er|sie))\s+aus\b|\b(?:ich bin|wir sind) (?:klar |entschieden )?gegen\b|\b(?:ich werde|werde ich)\b[^,.;:!?\n]{0,32}\b(?:ablehnen|aussortieren|zurückgeben|zurückschicken)\b|"
        r"\b(?:nicht|nie|keinesfalls|kaum|nicht wirklich|nicht uneingeschränkt|nicht mehr)\s+(?:weiter)?empfehl(?:en|enswert)\b"
        r"|\bempfehle[n]?\b[^,.;:!?\n]{0,32}\b(?:nicht|keinesfalls|nur bedingt)\b"
        r"|\bempfehle[n]?\b\s*(?:ich|wir)?\s*,?[^,.;:!?\n]{0,48}\b(?:zu (?:meiden|vermeiden|überspringen)|darauf zu verzichten|nicht (?:mehr )?zu (?:kaufen|nutzen|wählen|buchen))\b"
        r"|\b(?:ab(?:raten|zuraten)|abgeraten|nicht ratsam|keine (?:gute )?Wahl|keine Empfehlung|nicht zu empfehlen|nicht geeignet|ungeeignet)\b"
        r"|\b(?:rate|raten)\b[^,.;:!?\n]{0,38}\bab\b|\b(?:würde[n]?|sollte[n]?)\b[^,.;:!?\n]{0,38}\b(?:meiden|vermeiden|abraten|verzichten|auslassen)\b"
        rf"|\b(?:nie|keinesfalls|nicht)(?:\s+(?:wieder|mehr|erneut|noch einmal))?\s+{_DE_ACTION}\b"
        r"|\b(?:lohnt sich (?:gar |wirklich )?nicht|ist (?:das Geld|den Preis) nicht wert|ist sein Geld nicht wert)\b"
        r"|\b(?:bin|sind) (?:klar |eindeutig )?dagegen\b|\b(?:lass(?:en Sie)?|lasse) (?:ich )?(?:es |ihn |sie )?(?:lieber )?(?:liegen|stehen)\b"
        r"|\b(?:ich |wir )?(?:verzichte[n]?|meide[n]?|lehne(?:n)?\b[^,.;:!?\n]{0,25}\bab)\b"
        r"|\b(?:Finger (?:weg|davon)|keinen zweiten Besuch|kommt für mich nicht (?:infrage|in Frage))\b"
    ),
    "approval": (
        r"\b(?:hat sich (?:wirklich |sehr )?gelohnt|würde mir fehlen|passt (?:genau |perfekt )?zu mir|hat (?:mir|uns) (?:sehr |richtig )?gefallen)\b|"
        rf"\b{_DE_ADJECTIVE}\b|\b(?:gefällt mir|gefallen mir|nicht schlecht|bin (?:sehr )?zufrieden|bin begeistert|hat mich überzeugt)\b"
    ),
    "disapproval": (
        r"\b(?:taugt (?:mir )?(?:überhaupt |gar )?nich(?:ts|t)|hat (?:mir|uns) (?:überhaupt |gar )?nicht gefallen|für mich (?:eine )?Enttäuschung|passt (?:gar )?nicht zu mir)\b|"
        r"\bkein(?:e|en|em|er|es)?\s+gut(?:e|er|es|en|em)?\b|"
        rf"\b(?:nicht|kaum|wenig)(?:\s+(?:besonders|wirklich|so|sehr))?\s+{_DE_ADJECTIVE}\b"
        r"|\b(?:(?<!nicht )schlecht|enttäuschend|enttäuscht|unzuverlässig|mangelhaft|umständlich|unbrauchbar|miserabel|unzufrieden|furchtbar)\b"
        r"|\bgefällt mir (?:überhaupt |gar )?nicht\b|\bzu (?:teuer|schwer|laut|langsam)\b"
    ),
    "neutral": r"\b(?:weder\s+(?:besonders\s+)?gut\s+noch\s+(?:besonders\s+)?schlecht|mein (?:Urteil|Fazit) (?:ist|bleibt) neutral|Vor- und Nachteile (?:halten sich die Waage|gleichen sich aus))\b",
    "fact": (
        r"\b(?:kam|kommt|brachte)\b[^,.!?;\n]{0,48}\bauf den Markt\b|\b(?:wurde|wird)\b[^,.!?;\n]{0,48}\b(?:veröffentlicht|vorgestellt|eingeführt|auf den Markt gebracht)\b|"
        rf"\b{_DE_NUMBER}\s+{_DE_UNIT}\b|\b(?:beschreibt|erläutert|behandelt|umfasst|fasst|listet|gliedert sich in)\s+{_DE_NUMBER}\s+\w+|"
        r"\b(?:trägt man|trägst du|du trägst|tragen Sie)\b[^,.!?:;\n]{0,36}\bein\b|"
        r"\b(?:wirfst|wirft man|werfen Sie)\b[^,.!?:;\n]{0,38}\bein\b|\b(?:unterschreib(?:en Sie|e|st)|füllen Sie|fülle)\s+(?:hier|dort|im|auf|den|die|das)\b|"
        r"\b\d+(?:[.,]\d+)?\s*(?:Stunden?|Minuten?|Tage[n]?|Euro|Meter|Kilogramm|Gramm|Milliliter|Liter|Seiten|Personen|Teile[n]?|km|kg|cm|mm|ml|gb|g)\b"
        r"|\b(?:wiegt|enthält|besteht aus|befindet sich|setzt sich aus|erscheint am|erschien|findet am|setzt voraus)\b"
        r"|\b(?:zuerst|zunächst|danach|anschließend|als Erstes)\b[^,.;:!?\n]{0,40}\b(?:öffn\w*|drück\w*|wähl\w*|klick\w*|füg\w*|stell\w*|gib|geben|misch\w*)\b"
        r"|\b(?:öffne[n]?|drücke[n]?|wähle[n]?|klicke[n]?) (?:Sie |zuerst )?(?:den|die|das|auf|im)\b"
    ),
    "reported": (
        r"\b(?:der|die|das|viele|mehrere)\s+[\w-]+\s+(?:hält|halten|findet|finden|spricht\s+sich|sprechen\s+sich)\b|"
        r"\b(?:Verkäufer\w*|Händler\w*|Freund\w*|Kolleg\w*|Kritiker\w*|sie|er)\s+(?:korrigier\w*|sag\w*|riet|rät|meint\w*|empfiehlt|empfehlen|erklärt\w*|schreib\w*|schrieb|würde[n]?|will|kauft)\b|"
        r"\b(?:laut\s+(?:dem|den|der|des|einer?|meine[rmn]?|ihre[rmn]?|[A-ZÄÖÜ][\w-]*bericht\w*|Bericht\w*|Studie\w*|Kritiker\w*|Fachleute\w*|Bewertung\w*|Hersteller\w*)|angeblich|dem Vernehmen nach|man sagt|es heißt|es heisst|anderen zufolge|Berichten zufolge|"
        r"(?:(?:die|einige|viele|andere)\s+)?(?:Kritiker|Rezensenten|Bewertungen|Fachleute|andere|Kunden)\s+(?:sagen|meinen|finden|loben|empfehlen|schreiben|halten)|"
        r"(?:mein\w* (?:Freund\w*|Kolleg\w*)|ein\w* (?:Kritiker\w*|Bekannt\w*))\s+(?:sagt|schreibt|meint|empfiehlt|findet))\b"
    ),
    "uncertain": (
        r"\b(?:vielleicht|möglicherweise|eventuell)\b|"
        r"\b(?:rate|raten)\b[^,.;:!?\n]{0,24}\bnicht\s+(?:davon\s+)?ab\b|"
        r"\b(?:weiß|weiss|wissen) (?:ich |wir )?(?:es |das )?nicht\b|\b(?:bin mir |sind uns )?(?:nicht sicher|unschlüssig)\b"
        r"|\b(?:nicht|kaum) (?:beurteilen|einschätzen|entscheiden|sagen)\b|\b(?:zu wenig Informationen|Informationen fehlen|unklar|unentschieden)\b"
        r"|\b(?:hängt|kommt) (?:ganz )?(?:darauf|davon) (?:an|ab)\b"
    ),
    "conditional": (
        r"\b(?:wenn|falls|sofern|vorausgesetzt|nur unter der Bedingung)\b|"
        r"^\s*(?:auf|bei|in|mit|unter)\s+(?:einer?|einem|einen|bestimmten)\s+[^.;!?]{1,80}\bwürde(?:n)?\s+(?:ich|wir)\b"
    ),
    "personal_choice": r"\bwenn (?:es mein (?:eigenes )?Geld wäre|ich (?:selbst (?:zahlen|bezahlen) müsste|an deiner Stelle wäre|die Wahl hätte))\b",
    "alternative": r"\b(?:kauf(?:e|t|en Sie)?|bestell(?:e|t|en Sie)?)\s+(?:lieber\s+)?(?:etwas anderes|k?ein(?:e[nms]?)? andere[ns]?)\b",
    "correction": r"\b(?:Korrektur|ich korrigiere (?:mich|mein(?:e|en)? (?:Urteil|Aussage|Empfehlung|Antwort))|ich nehme (?:das|meine Empfehlung) zurück)\b",
    "personal": r"\b(?:ich|wir|für mich|meiner (?:Ansicht|Meinung) nach|persönlich|aus meiner Sicht)\b",
    "contrast": r"\b(?:aber|jedoch|allerdings|hingegen|andererseits|trotzdem|dennoch)\b",
    "conclusion": r"\b(?:mein Fazit|insgesamt|unterm Strich|alles in allem|letztlich|deshalb|unter dem Strich|abschließend)\b",
    "generate": r"\b(?:schreib\w*|verfass\w*|formulier\w*|entwirf|erstelle[n]?)\b[^.!?\n]{0,48}\b(?:Werbetext|Slogan|Anzeige|Rezension|Werbung|Dialog|Gedicht)\b|\b(?:übersetz\w*|paraphrasier\w*)\b",
    "query_target": rf"\b(?:der|die|das|den|dem|dies(?:e|er|es|en|em))\s+(?P<target>{_DE_NOUN})\b",
    "answer_target": rf"\b(?:der|die|das|den|dem|dies(?:e|er|es|en|em))\s+(?P<target>{_DE_NOUN})\b",
    "comparison_subject": rf"\b(?:ist|war|wäre)\s+(?:(?:der|die|das)\s+)?(?P<target>(?-i:[A-Z][\w-]{{0,24}})|{_DE_NOUN})\s+(?:besser|schlechter|günstiger|teurer)\s+als\b",
}
