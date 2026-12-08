"""Templates for the Reading Comprehension task."""

import typing as t

from ..data_models import PromptConfig
from ..languages import (
    ALBANIAN,
    BELARUSIAN,
    BOSNIAN,
    BULGARIAN,
    CATALAN,
    CROATIAN,
    CZECH,
    DANISH,
    DUTCH,
    ENGLISH,
    ESTONIAN,
    FAROESE,
    FINNISH,
    FRENCH,
    GERMAN,
    GREEK,
    HUNGARIAN,
    ICELANDIC,
    ITALIAN,
    LATVIAN,
    LITHUANIAN,
    LUXEMBOURGISH,
    NORWEGIAN,
    NORWEGIAN_BOKMÅL,
    NORWEGIAN_NYNORSK,
    POLISH,
    PORTUGUESE,
    ROMANIAN,
    SERBIAN,
    SLOVAK,
    SLOVENE,
    SPANISH,
    SWEDISH,
    UKRAINIAN,
)

if t.TYPE_CHECKING:
    from ..languages import Language

RC_TEMPLATES: dict["Language", PromptConfig] = {
    ALBANIAN: PromptConfig(
        default_prompt_prefix="Më poshtë janë tekste me pyetje dhe përgjigje.",
        default_prompt_template="Tekst: {text}\nPyetje: "
        "{question}\nPërgjigjuni shkurt: {label}",
        default_instruction_prompt="Tekst: {text}\n\nPërgjigjuni pyetjes së "
        "mëposhtme rreth tekstit të mësipërm sa më "
        "shkurt të jetë e mundur.\n\nPyetje: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    BELARUSIAN: PromptConfig(
        default_prompt_prefix="Ніжэй прыведзены тэксты з адпаведнымі пытаннямі і "
        "адказамі.",
        default_prompt_template="Тэкст: {text}\nПытанне: {question}\nАдкажыце "
        "коратка: {label}",
        default_instruction_prompt="Тэкст: {text}\n\nАдкажыце на наступнае "
        "пытанне пра тэкст вышэй як мага "
        "карацей.\n\nПытанне: {question}",
        default_prompt_label_mapping=dict(),
    ),
    BOSNIAN: PromptConfig(
        default_prompt_prefix="Slijede tekstovi s pitanjima i odgovorima.",
        default_prompt_template="Tekst: {text}\nPitanje: "
        "{question}\nOdgovorite kratko: {label}",
        default_instruction_prompt="Tekst: {text}\n\nOdgovorite na sljedeće "
        "pitanje o gornjem tekstu što "
        "kraće.\n\nPitanje: {question}",
        default_prompt_label_mapping=dict(),
    ),
    BULGARIAN: PromptConfig(
        default_prompt_prefix="Следват текстове със съответни въпроси и отговори.",
        default_prompt_template="Текст: {text}\nВъпрос: {question}\nОтговорете"
        " накратко: {label}",
        default_instruction_prompt="Текст: {text}\n\nОтговорете на следния въпрос"
        " относно текста по-горе възможно "
        "най-кратко.\n\nВъпрос: {question}",
        default_prompt_label_mapping=dict(),
    ),
    CATALAN: PromptConfig(
        default_prompt_prefix="Els textos següents contenen preguntes i respostes.",
        default_prompt_template="Text: {text}\nPregunta: {question}\nRespon "
        "breument: {label}",
        default_instruction_prompt="Text: {text}\n\nRespon la pregunta següent "
        "sobre el text anterior de la manera més breu "
        "possible.\n\nPregunta: {question}",
        default_prompt_label_mapping=dict(),
    ),
    CROATIAN: PromptConfig(
        default_prompt_prefix="Sljedeći tekstovi sadrže pitanja i odgovore.",
        default_prompt_template="Tekst: {text}\nPitanje: "
        "{question}\nOdgovorite kratko: {label}",
        default_instruction_prompt="Tekst: {text}\n\nOdgovorite na sljedeće "
        "pitanje o gornjem tekstu što "
        "kraće.\n\nPitanje: {question}",
        default_prompt_label_mapping=dict(),
    ),
    CZECH: PromptConfig(
        default_prompt_prefix="Následující texty obsahují otázky a odpovědi.",
        default_prompt_template="Text: {text}\nOtázka: {question}\nOdpovězte "
        "stručně: {label}",
        default_instruction_prompt="Text: {text}\n\nOdpovězte na následující "
        "otázku k výše uvedenému textu co "
        "nejstručněji.\n\nOtázka: {question}",
        default_prompt_label_mapping=dict(),
    ),
    DANISH: PromptConfig(
        default_prompt_prefix="Følgende er tekster med tilhørende spørgsmål og svar.",
        default_prompt_template="Tekst: {text}\nSpørgsmål: {question}\nSvar "
        "kort: {label}",
        default_instruction_prompt="Tekst: {text}\n\nBesvar følgende spørgsmål om"
        " teksten ovenfor så kort som "
        "muligt.\n\nSpørgsmål: {question}",
        default_prompt_label_mapping=dict(),
    ),
    GERMAN: PromptConfig(
        default_prompt_prefix="Im Folgenden finden Sie Texte mit den dazugehörigen "
        "Fragen und Antworten.",
        default_prompt_template="Text: {text}\nFragen: {question}\nAntworten "
        "Sie kurz: {label}",
        default_instruction_prompt="Text: {text}\n\nBeantworten Sie die folgende "
        "Frage zum obigen Text so kurz wie "
        "möglich.\n\nFrage: {question}",
        default_prompt_label_mapping=dict(),
    ),
    GREEK: PromptConfig(
        default_prompt_prefix="Ακολουθούν κείμενα με τις αντίστοιχες ερωτήσεις και "
        "απαντήσεις.",
        default_prompt_template="Κείμενο: {text}\nΕρώτηση: "
        "{question}\nΑπαντήστε σύντομα: {label}",
        default_instruction_prompt="Κείμενο: {text}\n\nΑπαντήστε στην παρακάτω "
        "ερώτηση σχετικά με το παραπάνω κείμενο όσο το"
        " δυνατόν πιο σύντομα.\n\nΕρώτηση: {question}",
        default_prompt_label_mapping=dict(),
    ),
    HUNGARIAN: PromptConfig(
        default_prompt_prefix="Az alábbiakban szövegek szerepelnek a hozzájuk tartozó "
        "kérdésekkel és válaszokkal.",
        default_prompt_template="Szöveg: {text}\nKérdés: "
        "{question}\nVálaszoljon röviden: {label}",
        default_instruction_prompt="Szöveg: {text}\n\nVálaszoljon az alábbi "
        "kérdésre a fenti szöveg alapján a lehető "
        "legrövidebben.\n\nKérdés: {question}",
        default_prompt_label_mapping=dict(),
    ),
    ENGLISH: PromptConfig(
        default_prompt_prefix="The following are texts with accompanying questions and "
        "answers.",
        default_prompt_template="Text: {text}\nQuestion: {question}\nAnswer "
        "briefly: {label}",
        default_instruction_prompt="Text: {text}\n\nAnswer the following question"
        " about the above text as briefly as "
        "possible.\n\nQuestion: {question}",
        default_prompt_label_mapping=dict(),
    ),
    SPANISH: PromptConfig(
        default_prompt_prefix="A continuación se presentan textos con sus preguntas y "
        "respuestas correspondientes.",
        default_prompt_template="Texto: {text}\nPregunta: {question}\nResponda"
        " brevemente: {label}",
        default_instruction_prompt="Texto: {text}\n\nResponda la siguiente "
        "pregunta sobre el texto anterior de la forma "
        "más breve posible.\n\nPregunta: {question}",
        default_prompt_label_mapping=dict(),
    ),
    ESTONIAN: PromptConfig(
        default_prompt_prefix="Järgnevad on tekstid koos küsimuste ja vastustega.",
        default_prompt_template="Tekst: {text}\nKüsimus: {question}\nVasta "
        "lühidalt: {label}",
        default_instruction_prompt="Tekst: {text}\n\nVasta järgmisele küsimusele "
        "ülaltoodud teksti kohta võimalikult "
        "lühidalt.\n\nKüsimus: {question}",
        default_prompt_label_mapping=dict(),
    ),
    FINNISH: PromptConfig(
        default_prompt_prefix="Seuraavassa on tekstejä ja niihin liittyviä kysymyksiä "
        "ja vastauksia.",
        default_prompt_template="Teksti: {text}\nKysymys: {question} \nVastaa "
        "lyhyesti: {label}",
        default_instruction_prompt="Teksti: {text}\n\nVastaa seuraavaan "
        "kysymykseen yllä olevasta tekstistä "
        "mahdollisimman lyhyesti.\n\nKysymys: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    FAROESE: PromptConfig(
        default_prompt_prefix="Hetta eru tekstir saman við spurningum og svar.",
        default_prompt_template="Tekstur: {text}\nSpurningur: "
        "{question}\nSvara stutt: {label}",
        default_instruction_prompt="Tekstur: {text}\n\nSvara hesum spurninginum "
        "um tekstin uppiyvir so stutt sum "
        "gjørligt.\n\nSpurningur: {question}",
        default_prompt_label_mapping=dict(),
    ),
    FRENCH: PromptConfig(
        default_prompt_prefix="Les textes suivants sont accompagnés de questions et de "
        "réponses.",
        default_prompt_template="Texte: {text}\nQuestion: {question}\nRépondez"
        " brièvement : {label}",
        default_instruction_prompt="Texte: {text}\n\nRépondez à la question "
        "suivante sur le texte ci-dessus aussi "
        "brièvement que possible.\n\nQuestion: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    ICELANDIC: PromptConfig(
        default_prompt_prefix="Eftirfarandi eru textar með tilheyrandi spurningum og "
        "svörum.",
        default_prompt_template="Texti: {text}\nSpurning: {question}\nSvaraðu "
        "stuttlega: {label}",
        default_instruction_prompt="Texti: {text}\n\nSvaraðu eftirfarandi "
        "spurningu um textann eins stuttlega og hægt "
        "er.\n\nSpurning: {question}",
        default_prompt_label_mapping=dict(),
    ),
    ITALIAN: PromptConfig(
        default_prompt_prefix="I testi che seguono sono accompagnati da domande e "
        "risposte.",
        default_prompt_template="Testo: {text}\nDomanda: {question}\nRispondi "
        "brevemente: {label}",
        default_instruction_prompt="Testo: {text}\n\nRispondi alla seguente "
        "domanda sul testo sopra nel modo più breve "
        "possibile.\n\nDomanda: {question}",
        default_prompt_label_mapping=dict(),
    ),
    LITHUANIAN: PromptConfig(
        default_prompt_prefix="Toliau pateikti tekstai su atitinkamais klausimais ir "
        "atsakymais.",
        default_prompt_template="Tekstas: {text}\nKlausimas: "
        "{question}\nAtsakykite trumpai: {label}",
        default_instruction_prompt="Tekstas: {text}\n\nAtsakykite į šį klausimą "
        "apie aukščiau pateiktą tekstą kuo "
        "trumpiau.\n\nKlausimas: {question}",
        default_prompt_label_mapping=dict(),
    ),
    LATVIAN: PromptConfig(
        default_prompt_prefix="Turpmāk seko teksti ar atbilstošiem jautājumiem un "
        "atbildēm.",
        default_prompt_template="Teksts: {text}\nJautājums: "
        "{question}\nAtbildiet īsi: {label}",
        default_instruction_prompt="Teksts: {text}\n\nAtbildiet uz šo jautājumu "
        "par iepriekš minēto tekstu pēc iespējas "
        "īsāk.\n\nJautājums: {question}",
        default_prompt_label_mapping=dict(),
    ),
    NORWEGIAN_BOKMÅL: PromptConfig(
        default_prompt_prefix="Her følger tekster med tilhørende spørsmål og svar.",
        default_prompt_template="Tekst: {text}\nSpørsmål: {question}\nSvar "
        "kort: {label}",
        default_instruction_prompt="Tekst: {text}\n\nBesvar følgende spørsmål om "
        "teksten ovenfor så kort som "
        "mulig.\n\nSpørsmål: {question}",
        default_prompt_label_mapping=dict(),
    ),
    DUTCH: PromptConfig(
        default_prompt_prefix="Hieronder volgen teksten met bijbehorende vragen en "
        "antwoorden.",
        default_prompt_template="Tekst: {text}\nVraag: {question}\nAntwoord "
        "kort: {label}",
        default_instruction_prompt="Tekst: {text}\n\nBeantwoord de volgende vraag"
        " over de bovenstaande tekst zo kort "
        "mogelijk.\n\nVraag: {question}",
        default_prompt_label_mapping=dict(),
    ),
    NORWEGIAN_NYNORSK: PromptConfig(
        default_prompt_prefix="Her følger tekster med tilhørende spørsmål og svar.",
        default_prompt_template="Tekst: {text}\nSpørsmål: {question}\nSvar "
        "kort: {label}",
        default_instruction_prompt="Tekst: {text}\n\nSvar på det følgjande "
        "spørsmålet om teksten ovanfor så kort som "
        "mogleg.\n\nSpørsmål: {question}",
        default_prompt_label_mapping=dict(),
    ),
    NORWEGIAN: PromptConfig(
        default_prompt_prefix="Her følger tekster med tilhørende spørsmål og svar.",
        default_prompt_template="Tekst: {text}\nSpørsmål: {question}\nSvar "
        "kort: {label}",
        default_instruction_prompt="Tekst: {text}\n\nBesvar følgende spørsmål om "
        "teksten ovenfor så kort som "
        "mulig.\n\nSpørsmål: {question}",
        default_prompt_label_mapping=dict(),
    ),
    ROMANIAN: PromptConfig(
        default_prompt_prefix="Iată texte cu întrebări și răspunsuri însoțite.",
        default_prompt_template="Text: {text}\nÎntrebare: "
        "{question}\nRăspundeți pe scurt: {label}",
        default_instruction_prompt="Text: {text}\n\nRăspundeți la următoarea "
        "întrebare despre textul de mai sus cât mai pe"
        " scurt.\n\nÎntrebare: {question}",
        default_prompt_label_mapping=dict(),
    ),
    POLISH: PromptConfig(
        default_prompt_prefix="Poniżej znajdują się teksty z towarzyszącymi "
        "pytaniami i odpowiedziami.",
        default_prompt_template="Tekst: {text}\nPytanie: {question}\nOdpowiedz"
        " krótko: {label}",
        default_instruction_prompt="Tekst: {text}\n\nOdpowiedz na następujące "
        "pytanie dotyczące powyższego tekstu jak "
        "najkrócej.\n\nPytanie: {question}",
        default_prompt_label_mapping=dict(),
    ),
    PORTUGUESE: PromptConfig(
        default_prompt_prefix="Os textos que se seguem são acompanhados de perguntas "
        "e respostas.",
        default_prompt_template="Texto: {text}\nPergunta: {question}\nResponda"
        " brevemente: {label}",
        default_instruction_prompt="Texto: {text}\n\nResponda à seguinte pergunta"
        " sobre o texto acima da forma mais breve "
        "possível.\n\nPergunta: {question}",
        default_prompt_label_mapping=dict(),
    ),
    SLOVENE: PromptConfig(
        default_prompt_prefix="Spodaj so besedila z ustreznimi vprašanji in odgovori.",
        default_prompt_template="Besedilo: {text}\nVprašanje: "
        "{question}\nOdgovorite na kratko: {label}",
        default_instruction_prompt="Besedilo: {text}\n\nNa naslednje vprašanje o "
        "zgornjem besedilu odgovorite čim "
        "krajše.\n\nVprašanje: {question}",
        default_prompt_label_mapping=dict(),
    ),
    SLOVAK: PromptConfig(
        default_prompt_prefix="Nasledujú texty s pridruženými otázkami a odpoveďami.",
        default_prompt_template="Text: {text}\nOtázka: {question}\nOdpovedzte "
        "stručne: {label}",
        default_instruction_prompt="Text: {text}\n\nOdpovedzte na nasledujúcu "
        "otázku týkajúcu sa textu uvedeného vyššie čo "
        "najstručnejšie.\n\nOtázka: {question}",
        default_prompt_label_mapping=dict(),
    ),
    SERBIAN: PromptConfig(
        default_prompt_prefix="Следе текстови са одговарајућим питањима и одговорима.",
        default_prompt_template="Текст: {text}\nПитање: {question}\nОдговорите"
        " укратко: {label}",
        default_instruction_prompt="Текст: {text}\n\nОдговорите на следеће питање"
        " о горњем тексту што краће.\n\nПитање: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    SWEDISH: PromptConfig(
        default_prompt_prefix="Nedan följer texter med tillhörande frågor och svar.",
        default_prompt_template="Text: {text}\nFråga: {question}\nSvara kort: {label}",
        default_instruction_prompt="Text: {text}\n\nBesvara följande fråga om "
        "texten ovan så kort som möjligt.\n\nFråga: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    UKRAINIAN: PromptConfig(
        default_prompt_prefix="Нижче наведені тексти з відповідними питаннями та "
        "відповідями.",
        default_prompt_template="Текст: {text}\nПитання: "
        "{question}\nВідповідайте коротко: {label}",
        default_instruction_prompt="Текст: {text}\n\nВідповідайте на наступне "
        "питання про наведений вище текст якомога "
        "коротше.\n\nПитання: {question}",
        default_prompt_label_mapping=dict(),
    ),
    LUXEMBOURGISH: PromptConfig(
        default_prompt_prefix="Folgend sinn Texter mat dozou gehéiereg Froen an "
        "Äntwerten.",
        default_prompt_template="Text: {text}\nFro: {question}\nÄntwert kuerz: {label}",
        default_instruction_prompt="Text: {text}\n\nBeäntwert déi folgend Fro zum"
        " Text hei uewen esou kuerz wéi "
        "méiglech.\n\nFro: {question}",
        default_prompt_label_mapping=dict(),
    ),
}
