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
        default_prompt_template="Tekst: {text}\nPyetje: {question}\nPërgjigje me sa "
        "më pak fjalë (vetëm përgjigjja): {label}",
        default_instruction_prompt="Tekst: {text}\n\nPërgjigjuni pyetjes së mëposhtme "
        "rreth tekstit të mësipërm me sa më pak fjalë (vetëm përgjigjja).\n\nPyetje: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    BELARUSIAN: PromptConfig(
        default_prompt_prefix="Ніжэй прыведзены тэксты з адпаведнымі пытаннямі і "
        "адказамі.",
        default_prompt_template="Тэкст: {text}\nПытанне: {question}\nАдказ як мага "
        "меншай колькасцю слоў (толькі адказ): {label}",
        default_instruction_prompt="Тэкст: {text}\n\nАдкажыце на наступнае пытанне "
        "пра тэкст вышэй як мага меншай колькасцю слоў (толькі адказ).\n\nПытанне: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    BOSNIAN: PromptConfig(
        default_prompt_prefix="Slijede tekstovi s pitanjima i odgovorima.",
        default_prompt_template="Tekst: {text}\nPitanje: {question}\nOdgovor sa što "
        "manje riječi (samo odgovor): {label}",
        default_instruction_prompt="Tekst: {text}\n\nOdgovorite na sljedeće pitanje o "
        "gornjem tekstu sa što manje riječi (samo odgovor).\n\nPitanje: {question}",
        default_prompt_label_mapping=dict(),
    ),
    BULGARIAN: PromptConfig(
        default_prompt_prefix="Следват текстове със съответни въпроси и отговори.",
        default_prompt_template="Текст: {text}\nВъпрос: {question}\nОтговор с "
        "възможно най-малко думи (само отговорът): {label}",
        default_instruction_prompt="Текст: {text}\n\nОтговорете на следния въпрос "
        "относно текста по-горе с възможно най-малко думи (само "
        "отговорът).\n\nВъпрос: {question}",
        default_prompt_label_mapping=dict(),
    ),
    CATALAN: PromptConfig(
        default_prompt_prefix="Els textos següents contenen preguntes i respostes.",
        default_prompt_template="Text: {text}\nPregunta: {question}\nResposta amb tan "
        "poques paraules com sigui possible (només la resposta): {label}",
        default_instruction_prompt="Text: {text}\n\nRespon a la següent pregunta "
        "sobre el text anterior amb tan poques paraules com sigui possible (només la "
        "resposta).\n\nPregunta: {question}",
        default_prompt_label_mapping=dict(),
    ),
    CROATIAN: PromptConfig(
        default_prompt_prefix="Sljedeći tekstovi sadrže pitanja i odgovore.",
        default_prompt_template="Tekst: {text}\nPitanje: {question}\nOdgovor sa što "
        "manje riječi (samo odgovor): {label}",
        default_instruction_prompt="Tekst: {text}\n\nOdgovorite na sljedeće pitanje o "
        "gornjem tekstu sa što manje riječi (samo odgovor).\n\nPitanje: {question}",
        default_prompt_label_mapping=dict(),
    ),
    CZECH: PromptConfig(
        default_prompt_prefix="Následující texty obsahují otázky a odpovědi.",
        default_prompt_template="Text: {text}\nOtázka: {question}\nOdpověď co nejméně "
        "slovy (pouze odpověď): {label}",
        default_instruction_prompt="Text: {text}\n\nOdpovězte na následující otázku k "
        "výše uvedenému textu co nejméně slovy (pouze odpověď).\n\nOtázka: {question}",
        default_prompt_label_mapping=dict(),
    ),
    DANISH: PromptConfig(
        default_prompt_prefix="Følgende er tekster med tilhørende spørgsmål og svar.",
        default_prompt_template="Tekst: {text}\nSpørgsmål: {question}\nSvar med så få "
        "ord som muligt (kun svaret): {label}",
        default_instruction_prompt="Tekst: {text}\n\nBesvar følgende spørgsmål om "
        "teksten ovenfor med så få ord som muligt (kun svaret).\n\nSpørgsmål: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    GERMAN: PromptConfig(
        default_prompt_prefix="Im Folgenden finden Sie Texte mit den dazugehörigen "
        "Fragen und Antworten.",
        default_prompt_template="Text: {text}\nFragen: {question}\nFragen Antwort in "
        "so wenigen Wörtern wie möglich (nur die Antwort): {label}",
        default_instruction_prompt="Text: {text}\n\nBeantworten Sie die folgende "
        "Frage zum obigen Text in so wenigen Wörtern wie möglich (nur die "
        "Antwort).\n\nFrage: {question}",
        default_prompt_label_mapping=dict(),
    ),
    GREEK: PromptConfig(
        default_prompt_prefix="Ακολουθούν κείμενα με τις αντίστοιχες ερωτήσεις και "
        "απαντήσεις.",
        default_prompt_template="Κείμενο: {text}\nΕρώτηση: {question}\nΑπάντηση με "
        "όσο το δυνατόν λιγότερες λέξεις (μόνο την απάντηση): {label}",
        default_instruction_prompt="Κείμενο: {text}\n\nΑπαντήστε την παρακάτω ερώτηση "
        "σχετικά με το παραπάνω κείμενο με όσο το δυνατόν λιγότερες λέξεις (μόνο την "
        "απάντηση).\n\nΕρώτηση: {question}",
        default_prompt_label_mapping=dict(),
    ),
    HUNGARIAN: PromptConfig(
        default_prompt_prefix="Az alábbiakban szövegek szerepelnek a hozzájuk tartozó "
        "kérdésekkel és válaszokkal.",
        default_prompt_template="Szöveg: {text}\nKérdés: {question}\nVálasz a lehető "
        "legkevesebb szóval (csak a választ): {label}",
        default_instruction_prompt="Szöveg: {text}\n\nVálaszoljon az alábbi kérdésre "
        "a fenti szöveg alapján a lehető legkevesebb szóval (csak a "
        "választ).\n\nKérdés: {question}",
        default_prompt_label_mapping=dict(),
    ),
    ENGLISH: PromptConfig(
        default_prompt_prefix="The following are texts with accompanying questions and "
        "answers.",
        default_prompt_template="Text: {text}\nQuestion: {question}\nAnswer in as few "
        "words as possible (answer only): {label}",
        default_instruction_prompt="Text: {text}\n\nAnswer the following question "
        "about the above text in as few words as possible (answer only).\n\nQuestion: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    SPANISH: PromptConfig(
        default_prompt_prefix="A continuación se presentan textos con sus preguntas y "
        "respuestas correspondientes.",
        default_prompt_template="Texto: {text}\nPregunta: {question}\nRespuesta en el "
        "menor número de palabras posible (solo la respuesta): {label}",
        default_instruction_prompt="Texto: {text}\n\nResponda la siguiente pregunta "
        "sobre el texto anterior en el menor número de palabras posible (solo la "
        "respuesta).\n\nPregunta: {question}",
        default_prompt_label_mapping=dict(),
    ),
    ESTONIAN: PromptConfig(
        default_prompt_prefix="Järgnevad on tekstid koos küsimuste ja vastustega.",
        default_prompt_template="Tekst: {text}\nKüsimus: {question}\nVasta "
        "võimalikult väheste sõnadega (ainult vastus): {label}",
        default_instruction_prompt="Tekst: {text}\n\nVasta järgmisele küsimusele "
        "ülevaltoodud teksti kohta võimalikult väheste sõnadega (ainult "
        "vastus).\n\nKüsimus: {question}",
        default_prompt_label_mapping=dict(),
    ),
    FINNISH: PromptConfig(
        default_prompt_prefix="Seuraavassa on tekstejä ja niihin liittyviä kysymyksiä "
        "ja vastauksia.",
        default_prompt_template="Teksti: {text}\nKysymys: {question} \nVastaa "
        "mahdollisimman vähin sanoin (vain vastaus): {label}",
        default_instruction_prompt="Teksti: {text}\n\nVastaa seuraavaan kysymykseen "
        "yllä olevasta tekstistä mahdollisimman vähin sanoin (vain "
        "vastaus).\n\nKysymys: {question}",
        default_prompt_label_mapping=dict(),
    ),
    FAROESE: PromptConfig(
        default_prompt_prefix="Hetta eru tekstir saman við spurningum og svar.",
        default_prompt_template="Tekstur: {text}\nSpurningur: {question}\nSvara við "
        "so fáum orðum sum gjørligt (bert svarið): {label}",
        default_instruction_prompt="Tekstur: {text}\n\nSvara hesum spurninginum um "
        "tekstin uppiyvir við so fáum orðum sum gjørligt (bert "
        "svarið).\n\nSpurningur: {question}",
        default_prompt_label_mapping=dict(),
    ),
    FRENCH: PromptConfig(
        default_prompt_prefix="Les textes suivants sont accompagnés de questions et de "
        "réponses.",
        default_prompt_template="Texte: {text}\nQuestion: {question}\nRéponse en "
        "aussi peu de mots que possible (uniquement la réponse): {label}",
        default_instruction_prompt="Texte: {text}\n\nRépondez à la question suivante "
        "sur le texte ci-dessus en aussi peu de mots que possible (uniquement la "
        "réponse).\n\nQuestion: {question}",
        default_prompt_label_mapping=dict(),
    ),
    ICELANDIC: PromptConfig(
        default_prompt_prefix="Eftirfarandi eru textar með tilheyrandi spurningum og "
        "svörum.",
        default_prompt_template="Texti: {text}\nSpurning: {question}\nSvaraðu með sem "
        "fæstum orðum (aðeins svarið): {label}",
        default_instruction_prompt="Texti: {text}\n\nSvaraðu eftirfarandi spurningu "
        "um textann með sem fæstum orðum (aðeins svarið).\n\nSpurning: {question}",
        default_prompt_label_mapping=dict(),
    ),
    ITALIAN: PromptConfig(
        default_prompt_prefix="I testi che seguono sono accompagnati da domande e "
        "risposte.",
        default_prompt_template="Testo: {text}\nDomanda: {question}\nRispondere con "
        "il minor numero di parole possibile (solo la risposta): {label}",
        default_instruction_prompt="Testo: {text}\n\nRispondi alla seguente domanda "
        "sul testo con il minor numero di parole possibile (solo la "
        "risposta).\n\nDomanda: {question}",
        default_prompt_label_mapping=dict(),
    ),
    LITHUANIAN: PromptConfig(
        default_prompt_prefix="Toliau pateikti tekstai su atitinkamais klausimais ir "
        "atsakymais.",
        default_prompt_template="Tekstas: {text}\nKlausimas: {question}\nAtsakykite "
        "kuo mažiau žodžių (tik atsakymą): {label}",
        default_instruction_prompt="Tekstas: {text}\n\nAtsakykite į šį klausimą apie "
        "aukščiau pateiktą tekstą kuo mažiau žodžių (tik atsakymą).\n\nKlausimas: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    LATVIAN: PromptConfig(
        default_prompt_prefix="Turpmāk seko teksti ar atbilstošiem jautājumiem un "
        "atbildēm.",
        default_prompt_template="Teksts: {text}\nJautājums: {question}\nAtbildēt ar "
        "pēc iespējas mazāk vārdiem (tikai atbildi): {label}",
        default_instruction_prompt="Teksts: {text}\n\nAtbildiet uz šo jautājumu par "
        "iepriekš minēto tekstu ar pēc iespējas mazāk vārdiem (tikai "
        "atbildi).\n\nJautājums: {question}",
        default_prompt_label_mapping=dict(),
    ),
    NORWEGIAN_BOKMÅL: PromptConfig(
        default_prompt_prefix="Her følger tekster med tilhørende spørsmål og svar.",
        default_prompt_template="Tekst: {text}\nSpørsmål: {question}\nSvar med så få "
        "ord som mulig (kun svaret): {label}",
        default_instruction_prompt="Tekst: {text}\n\nBesvar følgende spørsmål om "
        "teksten ovenfor med så få ord som mulig (kun svaret).\n\nSpørsmål: {question}",
        default_prompt_label_mapping=dict(),
    ),
    DUTCH: PromptConfig(
        default_prompt_prefix="Hieronder volgen teksten met bijbehorende vragen en "
        "antwoorden.",
        default_prompt_template="Tekst: {text}\nVraag: {question}\nAntwoord in zo "
        "weinig mogelijk woorden (alleen het antwoord): {label}",
        default_instruction_prompt="Tekst: {text}\n\nBeantwoord de volgende vraag "
        "over de bovenstaande tekst in zo weinig mogelijk woorden (alleen het "
        "antwoord).\n\nVraag: {question}",
        default_prompt_label_mapping=dict(),
    ),
    NORWEGIAN_NYNORSK: PromptConfig(
        default_prompt_prefix="Her følger tekster med tilhørende spørsmål og svar.",
        default_prompt_template="Tekst: {text}\nSpørsmål: {question}\nSvar med så få "
        "ord som mogleg (berre svaret): {label}",
        default_instruction_prompt="Tekst: {text}\n\nBesvar følgende spørsmål om "
        "teksten ovenfor med så få ord som mogleg (berre svaret).\n\nSpørsmål: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
    NORWEGIAN: PromptConfig(
        default_prompt_prefix="Her følger tekster med tilhørende spørsmål og svar.",
        default_prompt_template="Tekst: {text}\nSpørsmål: {question}\nSvar med så få "
        "ord som mulig (kun svaret): {label}",
        default_instruction_prompt="Tekst: {text}\n\nBesvar følgende spørsmål om "
        "teksten ovenfor med så få ord som mulig (kun svaret).\n\nSpørsmål: {question}",
        default_prompt_label_mapping=dict(),
    ),
    ROMANIAN: PromptConfig(
        default_prompt_prefix="Iată texte cu întrebări și răspunsuri însoțite.",
        default_prompt_template="Text: {text}\nÎntrebare: {question}\nRăspuns cu cât "
        "mai puține cuvinte posibil (doar răspunsul): {label}",
        default_instruction_prompt="Text: {text}\n\nRăspunde la următoarea întrebare "
        "referitoare la textul de mai sus cu cât mai puține cuvinte posibil (doar "
        "răspunsul).\n\nÎntrebare: {question}",
        default_prompt_label_mapping=dict(),
    ),
    POLISH: PromptConfig(
        default_prompt_prefix="Poniżej znajdują się teksty z towarzyszącymi "
        "pytaniami i odpowiedziami.",
        default_prompt_template="Tekst: {text}\nPytanie: {question}\nOdpowiedź z "
        "użyciem jak najmniejszej liczby słów (tylko odpowiedź): {label}",
        default_instruction_prompt="Tekst: {text}\n\nOdpowiedz na następujące pytanie "
        "dotyczące powyższego tekstu, używając jak najmniejszej liczby słów (tylko "
        "odpowiedź).\n\nPytanie: {question}",
        default_prompt_label_mapping=dict(),
    ),
    PORTUGUESE: PromptConfig(
        default_prompt_prefix="Os textos que se seguem são acompanhados de perguntas "
        "e respostas.",
        default_prompt_template="Texto: {text}\nPergunta: {question}\nResposta com o "
        "menor número de palavras possível (apenas a resposta): {label}",
        default_instruction_prompt="Texto: {text}\n\nResponde à seguinte pergunta "
        "sobre o texto acima com o menor número de palavras possível (apenas a "
        "resposta).\n\nPergunta: {question}",
        default_prompt_label_mapping=dict(),
    ),
    SLOVENE: PromptConfig(
        default_prompt_prefix="Spodaj so besedila z ustreznimi vprašanji in odgovori.",
        default_prompt_template="Besedilo: {text}\nVprašanje: {question}\nOdgovor s "
        "čim manj besedami (samo odgovor): {label}",
        default_instruction_prompt="Besedilo: {text}\n\nOdgovorite na naslednje "
        "vprašanje o zgornjem besedilu s čim manj besedami (samo "
        "odgovor).\n\nVprašanje: {question}",
        default_prompt_label_mapping=dict(),
    ),
    SLOVAK: PromptConfig(
        default_prompt_prefix="Nasledujú texty s pridruženými otázkami a odpoveďami.",
        default_prompt_template="Text: {text}\nOtázka: {question}\nOdpoveď čo "
        "najmenším počtom slov (iba odpoveď): {label}",
        default_instruction_prompt="Text: {text}\n\nOdpovedzte na nasledujúcu otázku "
        "týkajúcu sa textu uvedeného vyššie čo najmenším počtom slov (iba "
        "odpoveď).\n\nOtázka: {question}",
        default_prompt_label_mapping=dict(),
    ),
    SERBIAN: PromptConfig(
        default_prompt_prefix="Следе текстови са одговарајућим питањима и одговорима.",
        default_prompt_template="Текст: {text}\nПитање: {question}\nОдговор са што "
        "мање речи (само одговор): {label}",
        default_instruction_prompt="Текст: {text}\n\nОдговорите на следеће питање о "
        "горњем тексту са што мање речи (само одговор).\n\nПитање: {question}",
        default_prompt_label_mapping=dict(),
    ),
    SWEDISH: PromptConfig(
        default_prompt_prefix="Nedan följer texter med tillhörande frågor och svar.",
        default_prompt_template="Text: {text}\nFråga: {question}\nSvar med så få ord "
        "som möjligt (endast svaret): {label}",
        default_instruction_prompt="Text: {text}\n\nBesvara följande fråga om texten "
        "ovan med så få ord som möjligt (endast svaret).\n\nFråga: {question}",
        default_prompt_label_mapping=dict(),
    ),
    UKRAINIAN: PromptConfig(
        default_prompt_prefix="Нижче наведені тексти з відповідними питаннями та "
        "відповідями.",
        default_prompt_template="Текст: {text}\nПитання: {question}\nВідповідь "
        "якомога меншою кількістю слів (лише відповідь): {label}",
        default_instruction_prompt="Текст: {text}\n\nВідповідь на наступне питання "
        "про вищезазначений текст якомога меншою кількістю слів (лише "
        "відповідь).\n\nПитання: {question}",
        default_prompt_label_mapping=dict(),
    ),
    LUXEMBOURGISH: PromptConfig(
        default_prompt_prefix="Folgend sinn Texter mat dozou gehéiereg Froen an "
        "Äntwerten.",
        default_prompt_template="Text: {text}\nFro: {question}\nÄntwert mat sou mann "
        "Wierder wéi méiglech (nëmmen d'Äntwert): {label}",
        default_instruction_prompt="Text: {text}\n\nÄntwert d'Fro iwwer den Text hei "
        "uewen mat sou mann Wierder wéi méiglech (nëmmen d'Äntwert).\n\nFro: "
        "{question}",
        default_prompt_label_mapping=dict(),
    ),
}
