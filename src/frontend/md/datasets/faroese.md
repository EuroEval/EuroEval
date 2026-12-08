# 🇫🇴 Faroese

This is an overview of all the datasets used in the Faroese part of EuroEval. The
datasets are grouped by their task - see the [task overview](/tasks) for more
information about what these constitute.

## Sentiment Classification

### FoSent

This dataset was published in [this paper](https://aclanthology.org/2024.lrec-main.690/)
and is based on 170 news articles from the Faroese news sites
[Portalurin](https://portal.fo) and [Dimmalætting](https://dimma.fo). The sentiment
labels were manually annotated by two native speakers.

The original full dataset consists of 245 samples, which consisted of both a news
article, a chosen sentence from the article, and the sentiment label. We use both the
news article and the chosen sentence as two separate samples, to increase the size of
the dataset (keeping them within the same dataset split). In total, we use a 72 / 40 /
279 split for training, validation and testing, respectively.

Here are a few examples from the training split:

```json
{
  "text": "Eg koyri teg, tú koyrir meg Hetta er árstíðin, har vit vanliga fara í jólaborðhald at hugna okkum saman við vinum og starvsfeløgum. Og hóast vit kanska ikki hittast og koma saman á júst sama hátt, sum áðrenn korona rakti samfelagið, so eru óivað nógv sum kortini gleða seg til hesa tíðina við hugna og veitslulag Eins og undanfarin ár, fara Ráðið fyri Ferðslutrygd (í samstarvi við Betri Trygging og Trygd) at fremja átak fyri at steðga rúskoyring. Hetta verður gjørt við filminum  ”Eg koyri teg, tú koyrir meg”, ið er úrslitið av stóru hugskotskappingini hjá Ráðnum fyri Ferðslutrygd síðsta vetur. Filmslýsingin verður í hesum døgum víst í sjónvarpi, biografi og á sosialum miðlum. Brynhild Nolsøe í Lágabø úr Vági vann kappingina, og luttekur saman við vinfólki í lýsingini. Brynhild kennir sjálv til avbjóðingarnar av at vera partur av náttarlívinum í aðrari bygd, enn teirri tú býrt í. Tí bygdi hennara hugskot á egnar royndir. Í vinarbólkinum hjá Brynhild hava tey gjørt eina avtalu, ið byggir á tankan: ”Eg koyri teg, tú koyrir meg.” Hetta merkir, at tey skiftast um at koyra: - Avtalan er tann, at um eitt vinfólk er farið í býin og eg liggi heima, so ringja tey til mín, og eg fari upp at koyra tey. Um eg eri farin í býin og okkurt vinfólk liggur heima, so koma tey eisini upp at koyra meg. Tað er líkamikið um tað er morgun, dagur ella nátt, greiddi Brynhild frá í lýsingarfilminum, ið er komin burtur úr hugskotinum hjá Brynhild. Vit valdu at gera eina hugskotskapping, har ung fólk sluppu at seta dagsskránna, og úrslitið gjørdist hesin filmurin, ið byggir á tey hugskot, ið tey ungu sjálvi høvdu, sigur Lovisa Petersen Glerfoss, stjóri í Ráðnum fyri Ferðslutrygd. Eftir at vinnarin varð funnin, hevur Brynhild arbeitt saman við eini lýsingarstovu við at menna hugskotið til eina lidna lýsing. Í lýsingini síggja vit Brynhild og hennara vinfólk í býnum og á veg til hús. Í samráð við Brynhild er lýsingin blivin jalig og uppbyggjandi, heldur enn fordømandi og neilig. Hugburðurin til rúskoyring er broyttur munandi seinastu nógvu árini, og heili 98% av føroyingum siga at rúskoyring verður ikki góðtikin. Men kortini verða bilførarar javnan tiknir við promillu í blóðinum. Harafturat er rúskoyring orsøk til fjórðu hvørja deyðsvanlukku í ferðsluni, vísa tøl úr norðurlondum. Tí er tað eisini í 2021 týdningarmikið at tosa um at steðga rúskoyring! Átakið heldur fram hetta til nýggjárs og løgreglan ger rúskanningar, meðan átakið er. Eisini fer løgreglan at lata bilførarum, sum hava síni viðurskifti í ordan, snøggar lyklaringar við boðskapinum \"Eg koyri teg, tú koyrir meg\". ",
  "label": "positive"
}
```

```json
{
  "text": "Vestmanna skúli hevur hesar leiðreglur í sambandi við sjúkar næmingar: Tað er ógvuliga umráðandi at næmingar, sum ikki eru koppsettir, og hava verið í samband við fólk, sum eru testað positiv fyri koronu, halda tilmælini. ",
  "label": "neutral"
}
```

```json
{
  "text": "Landsverk arbeiður í løtuni við at fáa trailaran, sum er fult lastaður, upp aftur, og arbeiðið fer væntandi at taka nakrar tímar, tí stórar maskinur skulu til, og tær mugu koyra um Eiðiskarð fyri at koma til hjálpar. ",
  "label": "negative"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  Her eru nakrir tekstir flokkaðir eftir lyndi, sum kann vera 'positivt', 'neutralt' ella 'negativt'.
  ```

- Base prompt template:

  ```text
  Text: {text}
  Lyndi: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Tekstur: {text}

  Flokka lyndið í tekstinum. Svara við 'positivt', 'neutralt' ella 'negativt'.
  ```

- Label mapping:
  - `positive` ➡️ `positivt`
  - `neutral` ➡️ `neutralt`
  - `negative` ➡️ `negativt`

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset fosent
```

## Named Entity Recognition

### FoNE

This dataset was published in [this paper](https://aclanthology.org/2023.nodalida-1.74/)
and is based on news articles from [Sosialurin](http://www.sosialurin.fo/). The named
entities were automatically tagged, but verified manually. They use a superset of the
CoNLL-2003 dataset, with the following additional entity types: `Date`, `Money`,
`Percent` and `Time`. We remove these additional entity types from our dataset and keep
only the original CoNLL-2003 entity types (`PER`, `ORG`, `LOC`, `MISC`).

The original full dataset consists of 6,286 samples, which we split into 1,024 / 256 /
2,048 samples for training, validation and testing, respectively.

Here are a few examples from the training split:

```json
{
  'tokens': array(['Millum', 'teirra', 'er', 'Tommy', 'Petersen', ',', 'sum', 'eitt', 'skifti', 'hevði', 'ES', 'sum', 'sítt', 'málsøki', 'í', 'Tinganesi', '.'], dtype=object),
  'labels': array(['O', 'O', 'O', 'B-PER', 'I-PER', 'O', 'O', 'O', 'O', 'O', 'B-ORG', 'O', 'O', 'O', 'O', 'B-LOC', 'O'], dtype=object)
}
```

```json
{
  'tokens': array(['Fleiri', 'læraratímar', 'skulu', 'í', 'ár', 'brúkast', 'á', 'HF', '-', 'skúlanum', 'í', 'Klaksvík', ',', 'men', 'sambært', 'leiðaranum', 'á', 'skúlanum', 'hevur', 'tað', 'bara', 'við', 'sær', ',', 'at', 'lærarar', ',', 'sum', 'eru', 'búsitandi', 'í', 'Klaksvík', ',', 'koma', 'at', 'ferðast', 'minni', 'á', 'Kambsdal', 'og', 'ístaðin', 'brúka', 'meira', 'undirvísingartíð', 'í', 'býnum', '.'], dtype=object),
  'labels': array(['O', 'O', 'O', 'O', 'O', 'O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O'], dtype=object)
}
```

```json
{
  'tokens': array(['Soleiðis', ',', 'at', 'Starvsstovan', 'kann', 'fylgja', 'við', ',', 'at', 'tað', 'ikki', 'er', 'nýliga', 'heilivágsviðgjørdur', 'fiskur', ',', 'sum', 'tikin', 'verður', '.'], dtype=object),
  'labels': array(['O', 'O', 'O', 'B-ORG', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O'], dtype=object)
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 8
- Prefix prompt:

  ```text
  Her eru nakrir setningar og nakrar JSON orðabøkur við nevndar eindir, sum eru í setningunum.
  ```

- Base prompt template:

  ```text
  Setningur: {text}
  Nevndar eindir: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Setningur: {text}

  Greinið nevndu einingarnar í setningunni. Þú ættir að skila þessu sem JSON orðabók með lyklunum 'persónur', 'staður', 'felagsskapur' og 'ymiskt'. Gildin ættu að vera listi yfir nevndu einingarnar af þeirri gerð, nákvæmlega eins og þær koma fram í setningunni.
  ```

- Label mapping:
  - `B-PER` ➡️ `persónur`
  - `I-PER` ➡️ `persónur`
  - `B-LOC` ➡️ `staður`
  - `I-LOC` ➡️ `staður`
  - `B-ORG` ➡️ `felagsskapur`
  - `I-ORG` ➡️ `felagsskapur`
  - `B-MISC` ➡️ `ymiskt`
  - `I-MISC` ➡️ `ymiskt`

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset fone
```

### Unofficial: WikiANN-fo

This dataset was part of the WikiANN dataset (also known as PAN-X), published in
[this paper](https://aclanthology.org/P17-1178/). It is based on Wikipedia articles, and
the labels have been automatically annotated using knowledge base mining. There are no
`MISC` entities in this dataset, so we only keep the `PER`, `LOC` and `ORG` entities.

The original full dataset consists of an unknown amount of samples, which we split into
1,024 / 256 / 2,048 samples for training, validation and testing, respectively.

Here are a few examples from the training split:

```json
{
  'tokens': array(["'", "''", 'Pólland', "''", "'"], dtype=object),
  'labels': array(['O', 'O', 'B-LOC', 'O', 'O'], dtype=object)
}
```

```json
{
  'tokens': array(['Skulu', 'úrvalssvimjararnir', 'betra', 'úrslit', 'síni', ',', 'so', 'er', 'neyðugt', 'hjá', 'teimum', 'at', 'fara', 'uttanlands', 'at', 'venja', '(', 'Danmark', ',', 'USA', ')', ';', 'hinvegin', 'minkar', 'hetta', 'um', 'kappingina', 'hjá', 'teimum', 'heimligu', 'svimjarunum', '.'], dtype=object),
  'labels': array(['O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O'], dtype=object)
}
```

```json
{
  'tokens': array(['Norðuramerika', '-', '16', '%'], dtype=object),
  'labels': array(['B-LOC', 'O', 'O', 'O'], dtype=object)
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 8
- Prefix prompt:

  ```text
  Her eru nakrir setningar og nakrar JSON orðabøkur við nevndar eindir, sum eru í setningunum.
  ```

- Base prompt template:

  ```text
  Setningur: {text}
  Nevndar eindir: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Setningur: {text}

  Greinið nevndu einingarnar í setningunni. Þú ættir að skila þessu sem JSON orðabók með lyklunum 'persónur', 'staður', 'felagsskapur' og 'ymiskt'. Gildin ættu að vera listi yfir nevndu einingarnar af þeirri gerð, nákvæmlega eins og þær koma fram í setningunni.
  ```

- Label mapping:
  - `B-PER` ➡️ `persónur`
  - `I-PER` ➡️ `persónur`
  - `B-LOC` ➡️ `staður`
  - `I-LOC` ➡️ `staður`
  - `B-ORG` ➡️ `felagsskapur`
  - `I-ORG` ➡️ `felagsskapur`
  - `B-MISC` ➡️ `ymiskt`
  - `I-MISC` ➡️ `ymiskt`

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset wikiann-fo
```

## Linguistic Acceptability

### ScaLA-fo

This dataset was published in [this paper](https://aclanthology.org/2023.nodalida-1.20/)
and was automatically created from the
[Faroese Universal Dependencies treebank](https://github.com/UniversalDependencies/UD_Faroese-FarPaHC)
by assuming that the documents in the treebank are correct, and corrupting the samples
to create grammatically incorrect samples. The corruptions were done by either removing
a word from a sentence, or by swapping two neighbouring words in a sentence. To ensure
that this does indeed break the grammaticality of the sentence, a set of rules were used
on the part-of-speech tags of the words in the sentence.

The original dataset consists of 1,621 samples, from which we use 1,024 / 256 / 1,024
samples for training, validation and testing, respectively (so 3,328 samples used in
total). These splits are used as-is in the framework.

Here are a few examples from the training split:

```json
{
  "text": "Hann talaði tí í samkomuhúsinum við Jödarnar og við teir, sum óttaðust Guð, og á torginum hvönn dag við teir, sum hann har hitti við.",
  "label": "correct"
}
```

```json
{
  "text": "Hann finnur fyrst bróður sín, Símun, og sigur við hann: \"hava Vit funnið Messias\" sum er tað sama sum Kristus; tað er: salvaður.",
  "label": "incorrect"
}
```

```json
{
  "text": "Hetta hendi tríggjar ferðir, og alt fyri eitt varð luturin tikin upp aftur himmals til.",
  "label": "incorrect"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 12
- Prefix prompt:

  ```text
  Hetta eru nakrir setningar og um teir eru mállæruliga rættir.
  ```

- Base prompt template:

  ```text
  Setningur: {text}
  Mállæruliga rættur: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Setningur: {text}

  Greinið hvort setningurin er mállæruliga rættur ella ikki. Svarið skal vera 'ja' um setningurin er rættur og 'nei' um hann ikki er.
  ```

- Label mapping:
  - `correct` ➡️ `ja`
  - `incorrect` ➡️ `nei`

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset scala-fo
```

## Pairwise Linguistic Acceptability

### Unofficial: FoBLiMP Pairwise Linguistic Acceptability

FoBLiMP Pairwise Linguistic Acceptability is a Faroese subject–verb agreement
benchmark converted from the `multiblimp` split of
[FoBLiMP](https://huggingface.co/datasets/jekunz/FoBLiMP). The conversion preserves
all 232 source pairs and their raw sentence text. The source split revision is
`2a87620eacf2a7f007222d7ffad84919f4d62d57`.

Training and test splits contain 32 and 200 pairs, respectively, with no validation
split. Pairs connected by any repeated candidate sentence, in either the correct or
incorrect position, are kept together; the resulting splits have no shared candidate
sentences. Pair IDs are source-row positions. Candidate order is deterministically
shuffled with seed 4242, and labels `a` and `b` identify the grammatical sentence's
shown position. Repeated sentences are retained, so pair rows should not be treated
as independent observations.

FoBLiMP originates in MultiBLiMP, described by [Jumelet, Weissweiler, and Bisazza
(2025)](https://arxiv.org/abs/2504.02768). The Faroese subset and its provenance are
described in [Kunz, Debess, and Simonsen
(2025)](https://arxiv.org/abs/2510.00810), *Family Matters: Language Transfer and
Merging for Adapting Small LLMs to Faroese*. The agreement subset inherits
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The upstream collection
also credits [Scalvini et al. (2025)](https://aclanthology.org/2025.nodalida-1.62/)
for its translation pairs; those pairs are excluded here. Accuracy is used as the
evaluation metric.

Here are three examples from the training split:

```json
{
  "text": "Hvør setningur er grammatiskt rættur?\nVel setningin, sum hevur rætt samsvar millum grundlið og sagnorð.\na. Býurin er eisini høvuðsstaður, har býr drotningin, og har eru Fólkatingið og stjórnin.\nb. Býurin er eisini høvuðsstaður, har búgvi drotningin, og har eru Fólkatingið og stjórnin.",
  "label": "a",
  "pair_id": "0"
}
```

```json
{
  "text": "Hvør setningur er grammatiskt rættur?\nVel setningin, sum hevur rætt samsvar millum grundlið og sagnorð.\na. Í fótbólti spæli hon sum málmaður.\nb. Í fótbólti spælir hon sum málmaður.",
  "label": "b",
  "pair_id": "1"
}
```

```json
{
  "text": "Hvør setningur er grammatiskt rættur?\nVel setningin, sum hevur rætt samsvar millum grundlið og sagnorð.\na. Soleiðis sigi amerikanska grundlógin.\nb. Soleiðis sigur amerikanska grundlógin.",
  "label": "b",
  "pair_id": "2"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  Hetta eru fleirvalsspurningar (við svarum).
  ```

- Base prompt template:

  ```text
  Spurningur: {text}
  Svar: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Spurningur: {text}

  Svara spurninginum omanfyri við {labels_str}, og ongum øðrum.
  ```

- Label mapping: automatic mapping for `a` and `b`.

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset foblimp-pairwise-linguistic-acceptability
```

## Reading Comprehension

### FoQA

This dataset was published in [this paper](https://doi.org/10.48550/arXiv.2502.07642)
and is based on the Faroese Wikipedia. The questions and answers were automatically
generated using GPT-4-turbo, which were verified by a native speaker, and some of them
were also corrected by the same native speaker.

The original full dataset consists of 2,000 samples, and we split these into 848 / 128 /
1,024 samples for training, validation and testing, respectively.

Here are a few examples from the training split:

```json
{
  "context": "Felagsskapur ST fyri undirvísing, vísindum og mentan (á enskum: United Nations Educational, Scientific and Cultural Organization, stytt UNESCO) er ein serstovnur undir Sameindu Tjóðum, stovnaður í 1946. Endamálið við felagskapinum er at menna útbúgving, gransking og mentan og at fremja samstarv millum tey 195 limalondini og teir 8 atlimirnar, ið eru Føroyar, Curaçao, Aruba, Jomfrúoyggjar, Caymanoyggjar, Makao, Niðurlendsku Antillurnar og Tokelau. Føroyar fingu atlimaskap í 2009 . Atlimaskapur gevur øll tey somu rættindi sum limaskapur. Limalondini skipa seg við hvør síni UNESCO nevnd. Fyrsta føroyska UNESCO nevndin varð skipað í mai 2012. \n\nUNESCO tekur sær millum annað av at meta um, hvørji pláss í heiminum skulu fáa status sum World Heritage Sites (heimsarvur). Limalond UNESCO samtyktu í 1972 millumtjóðasáttmálan um at verja heimsins mentanar- og náttúruarv. Orsøkin er vandin fyri, at náttúruøki, fornfrøðilig minnismerki og mentanarvirði forfarast orsakað av ferðafólkavinnu, dálking, kríggi ella vanligari órøkt.\n\nHygg eisini at \n\n Millumtjóðasáttmáli UNESCO um vernd av heimsins mentanar- og náttúruarvi.\n\nKeldur\n\nSlóðir úteftir \n\n UNESCO World Heritage Centre\n\nST\nHeimsarvar",
  "question": "Hvat góðkendu UNESCO-limalondini í 1972?",
  "answers": {
    "answer_start": array([806]),
    "text": array(["millumtjóðasáttmálan um at verja heimsins mentanar- og náttúruarv"], dtype=object)
  }
}
```

```json
{
  "context": "Levi Niclasen, sum yrkjari betri kendur sum Óðin Ódn (føddur 1. mai 1943 á Tvøroyri, uppvaksin í Hvalba) er ein føroyskur rithøvundur, tónleikari, lærari og politikari. \n\nAftan á barnaskúlan arbeiddi hann í kolinum í Hvalba. Í 1957 stovnaði hann saman við brøðum sínum ein tónleikabólk, og brátt blivu teir kendir sum Hvalbiarbrøðurnir. Teir góvu út tvær stak plátur í 1962. Hann var í Grønlandi 1960 og 1961 og arbeiddi á landi í Føroyingahavnini fyri Nordafar. \nHann fór síðan á læraraskúla í Havn og tók prógv frá Føroya Læraraskúla í 1967. Var settur sum lærari við Hvalbiar skúla 1. august 1967. Hevur verið skúlaleiðari við Hvalbiar skúla frá 1. august 1979. Hann hevur eisini verið á Fróðskaparsetri Føroya og fullført nám í føroyskum og bókmentum 1969-70. Hann hevur útgivið fleiri yrkingasøvn og eisini eitt stuttsøgusavn og eina bók við bæði yrkingum og stuttsøgum. Hann hevur eisini týtt tvær bøkur til føroyskt.\n\nÚtgávur  \nGivið út á egnum forlagi:\nHvirlur (yrkingasavn) 1970\nEg eri í iva (yrkingasavn) 1970 \nTey í urðini (søgusavn) 1973 \nReyðibarmur (yrkingar og stuttsøgur) 1974\nViðrák og Mótrák (yrkingasavn) 1975\nÓttast ikki (yrkingasavn) 1975\nNívandi niða (yrkingasavn) 1983 \nLovað er lygnin (yrkingasavn) 1983 \nEg eigi eina mynd (yrkingasavn) 1987\n\nTýðingar \nEydnuríki prinsurin (Oscar Wilde) (Føroya Lærarafelag 1977). \nHeilaga landið (Pär Lagerkvist) (felagið Varðin 1986).\n\nFamilja \nForeldur: Thomasia Niclasen, f. Thomasen á Giljanesi í Vágum og Hentzar Niclasen, kongsbóndi á Hamri í Hvalba. Giftist í 1971 við Súsonnu Niclasen, f. Holm. Hon er fødd í Hvalba í 1950. Tey eiga tríggjar synir: Tórarinn, Tóroddur og Njálur.\n\nKeldur \n\nFøroyskir týðarar\nFøroyskir rithøvundar\nFøroyskir yrkjarar\nFøroyskir lærarar\nHvalbingar\nFøðingar í 1943",
  "question": "Hvar var Levi Niclasen settur í starv í Grønlandi í 1961?",
  "answers": {
    "answer_start": array([431]),
    "text": array(["Føroyingahavnini"], dtype=object)
  }
}
```

```json
{
  "context": "Giro d'Italia (á føroyskum Kring Italia) er ein av teimum trimum stóru teinasúkklukappingunum og verður hildin hvørt ár í mai/juni og varir í 3 vikur. Kappingin fer fram í Italia, men partar av kappigini kunnu eisini fara fram í onkrum ørðum landi í Evropa, t.d. byrjaði Giro d'Italia í Niðurlondum í 2016 og í Danmark í 2014.\n\nGiro d'Italia varð fyrstu ferð hildið í 1909, har ið tilsamans 8 teinar á 2448\xa0km vóru súkklaðir. Kappingin er saman við Tour de France og Vuelta a España ein av teimum trimum klassisku teinakappingunum, har Tour de France tó er tann mest týðandi.\n\nHar tann fremsti súkklarin í Tour de France er kendur fyri at súkkla í gulari troyggju, so súkklar fremsti súkklarin í Giro d´Italia í ljósareyðari troyggju, á italskum nevnd Maglia rosa. Tann fremsti fjallasúkklarin súkklar í grønari troyggju (Maglia Verde), meðan súkklarin við flestum stigum koyrir í lilla (Maglia ciclimano). Í 2007 varð tann hvíta ungdómstroyggjan innførd aftur, eftir at hon hevði verið burturi í nøkur ár, hon nevnist Maglia Bianca.\n\nTríggir súkklarar hava vunnið kappingina fimm ferðir: Alfredo Binda, Fausto Coppi og Eddy Merckx. Italiumaðurin Felice Gimondi hevur staðið á sigurspallinum níggju ferðir, har hann tríggjar ferðir hevur vunnið, tvær ferðir á øðrum plássi og fýra ferðir á triðjaplássi.\n\nYvirlit yvir vinnarar\n\nByrjan í øðrum londum\n\nKeldur \n\nGiro d'Italia",
  "question": "Hvør hevur fimm ferðir vunnið Giro d'Italia?",
  "answers": {
    "answer_start": array([1089]),
    "text": array(["Alfredo Binda, Fausto Coppi og Eddy Merckx"], dtype=object)
  }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 4
- Prefix prompt:

  ```text
  Hetta eru tekstir saman við spurningum og svar.
  ```

- Base prompt template:

  ```text
  Tekstur: {text}
  Spurningur: {question}
  Svara við í mesta lagi trimum orðum: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Tekstur: {text}

  Svara hesum spurninginum um tekstin uppiyvir við í mesta lagi trimum orðum.

  Spurningur: {question}
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset foqa
```

### Unofficial: MultiWikiQA-fo

This dataset was published in [this paper](https://doi.org/10.48550/arXiv.2509.04111)
and contains Wikipedia articles with LLM-generated questions and answers in 300+
languages.

The original full dataset consists of 5,000 samples in a single split. We use a 1,024 /
256 / 2,048 split for training, validation and testing, respectively, sampled randomly.

Here are a few examples from the training split:

```json
{
    "context": 'Ali Babba- og 49 aðrar blaðgreinir er eitt savn við fimmti greinum, ið Høgni Mohr hevur skrivað og latið prentað í Dimmalætting og Vinnuvitan frá desember 2004 til februar 2006.\n\nSøgugongd \nGreinasavnið snýr seg um fólk, sum búgva í Føroyum, og onnur, ið hava tilknýti til hetta landið, men búgva uttanlands. Tekstirnir hava sum innihald trý eyðkend sløg av menniskjum: tey ávísu ókendu, sum standa aftan fyri tey kendu; onnur, ið eru mitt í einum serliga spennandi starvi; og hini, ið virka fremst í vinnulívinum. Savnið er sostatt grundað á tríggjar greinarøðir, ið júst eru greiddar úr hondum eftir hesum trimum leistum.\n\nLes eisini \nMohr, Høgni (2010) Tá deyðin verður avdúkaður. Øgiliga egið forlag. ISBN 9789991880518Styrkin í bókini er tann beinrakna tekstin, tær hugtakandi, men knøppu orðingarnar, miðlingin av sterkum menniskjaligum kenslum, stúran, gleði, ótta og sorg, og so tann einfalda, positiva mennsikjafatanin \xa0- Erhard Jacobsen, ummælari.Mohr, Høgni (2017) Fractura nasi. Øgiliga egið forlag. ISBN 9789991880525. Kirsten Brix týtt til danskt 2019. Danskt heiti Rejse for livet. forlag Amanda Books. Seld til filmframleiðslu í 2018.Hon er í passandi flogferð, skrivingin. Floygd, sum eingin annar tekstur eg nýligani havi lisið. Síðst eg kendi meg so væl í felag við hin skrivandi var, tá eg læs Bommhjarta hjá Jóanesi Nielsen, sum kom í fjør. Ein smittandi respektleys søga, sum hemningsleys gongur sínar egnu leiðir. Men aftanfyri hómast ein leitan eftir egnum upphavi. Hví bleiv eg sum eg bleiv, er skuggaspurningur høvundans \xa0- Birgir Kruse, ummælari.Mohr, Høgni (2018) Slepp tær til heiti fani. Øgiliga egið forlag. ISBN 9789991880532. Tekningar: Astrid Andreasen.Tað smakkar bara so væl at lesa hasi orðini. Ikki tí eg havi nakað ímóti Gerhardi ella Javnaðarflokkinum í Avhaldslosjuni, men bara tí at eg síggi spælandi orðalagið, sum ikki er eitt stívrent kvæðaørindi at fáa bókstavarím til skúlabrúks, men beint fram brúksføroyskt loyst úr lagdi \xa0- Birgir Kruse, ummælari.Mohr, Høgni (2019) mær dámar ikki høgna hoydal. Øgiliga egið forlag. ISBN 9789991880549\n\nTýtt og ritstjórnað \n2006 - Askur og Embla (týtt), Bókadeild Føroya lærarafelags, 204 síður.\n\n2013 - Sannleikin um ástarævintýrið (týtt og ritstjórnað), Øgiliga egið forlag, 35 síður.\n\nKeldur',
    "question": 'Hvør er útgávandi av bókini "Mær dámar ikki Høgna Hoydal?"',
    "answers": {
        "answer_start": array([684]),
        "text": array(['Øgiliga egið forlag'], dtype=object)
    }
}
```

```json
{
    "context": 'Ævintýr eru sum skaldskaparslag munnbornar søgur um vanlig folk í einum yvirnatúrligum heimi. Heitið veður nýtt um fleiri sløg av søgum, ið als ikki øll hava sama yivrnatúrliga innihald. Antti Aarne og Stith Thompson hava gjørt eina skrá yvir heimsins ævintýr. Har eru tey skift sundur í 5 høvuðsbólkar ella týpur. Sum annar munnborin skaldskapur hava ævintýrini ongan kendan høvund ella upprunaligan form. Tey kennast aftur eftir greining av søgugongd og innihaldi, og á tann hátt hava Aarne og Thompson skift tey sundur í týpur hvørja við sínum nummari og stavunum AT frammanfyri. Hesar týpur og høvuðsbólkar eru: I Djóraævintýr (AT 1-299), II Eginlig ævintýr (AT 300-1199), III Skemtiævintýr (AT 1200-1999), IV Formilævintýr (AT 2000-2399) og V Ymisk ævintýr (AT 2400.2499). Hesin seinasti bólkurin umfatar tey ævintýr, ið høvundarnir ikki fingu at hóska til hinar bólkarnar. \n\nÍ øllum vanligum brúki verður oftast hugsað um søgurnar í bólki II, tá talan er um ævintýr. Serstakliga kanska undirbólk A, ið verður kallaður Gandaævintýr (AT 300-749). Í hesum bólki eru m.a. tær væl kendu søgurnar um ein fátækan drong, ið bjargar eini prinsessu, sum trøll við níggju høvdum ella onkur onnur yvirnatúrlig vera hevur tikið; í endanum giftist drongurin við prinsessuni og verður kongur. Ella eina fátæka gentu, ið bjargar einum prinsi, sum ofta er umskaptur til okkurt andskræmiligt, og síðani giftist við honum og gerst drotning. Øll liva síðani lukkuliga. \n\nHóast ævintýr sum skaldskaparslag upprunaliga eru munnbornar søgur, kenna vit tey nú í tíðini best og ivaleyst bert úr ritstjórnaðum, prentaðum útgávum. Charles Perrault (1628-1703) var hin fyrsti at geva út eitt savn við søgum, ið eru ritstjórnað ævintýr. Bókin kom í 1697 og nenvdist Søgur og frásagnir úr farnum tíðum við undirheitinum "Gásamóðir sigur frá" (Les Contes de ma Mère l’Oye). Millum søgurnar í hesum savni eru so víðagitnar søgur sum Reyðhetta, Tornarósa og Øskufía. Perrault óttaðist bókmentaliga og mentanarliga smakkin í tíðini, lagaði søgurnar til, sum honum tókti best og gav tær út í navninum á 10 ára gamla syni sínum. Bókin gjørdist ómetaliga væl umtókt og var sum frá leið týdd til flestøll fjølment evropeisk mál. Seinni fóru fólk aðrastaðni at savna og skriva upp ævintýr, og summpart við beinleiðis fyrimynd í søgunum hjá Perrault komu serliga í 19. øld fleiri kend søvn við ritstjórnaðum ævintýrum. Kendast eru ævintýrini hjá týskarunum Jacob og Wilhelm Grimm. Eisini í Norðurlondum vaks áhugin, og millum kendastu útgávur eru tær hjá Ewald Tang Christensen í Danmark, Asbjørnsen og Moe í Noregi, og Jóni Árnasyni í Íslandi. \n\nÍ Føroyum tók Jakob Jakobsen tráðin upp, og í árunum 1898-1901 gav hann út savn sítt við føroyskum sagnum og ævintýrum. Eisini hann ritstjórnaði søgurnar, sum hann savnaði, so vit kunnu siga, at soleiðis sum vit lesa tær hjá honum, hava tær ikki verið sagdar honum. Hansara ritstjórnan er mest av málsligum slag. Hann flytur munnliga frásøgn í skrift við teimum tillagingum, ið tá eru neyðugar, og hartil reinsar hann frásøgnina fyri útlendskan málburð. Mangt bendir á, at ævintýr valla eru gamal skaldskapur í Føroyum. Tað tykist, sum tey eru komin í munnliga frásøgn í Føroyum eftir fólksligum, einahelst donskum útgávum. Men sum væntandi er í munnligari søgulist, hava fólk lagað tey til so við og við, so tey ofta hava føroyskan dám í mongum lutum. Summi teirra eru tó ivaleyst gomul í Føroyum.\n\nKeldur \n\n Kirsten Brix: "Drongurin, ið burturtikin varð av sjótrøllakonginum", Varðanum bd. 59 1992, s. 188-219. \n Jakob Jakobsen: Færøske Folkesagn og Æventyr 1899-1901.\n\nÆvintýr\nFólkaminni',
    "question": 'Hvat var heitið á bókini eftir Charles Perrault?',
    "answers": {
        "answer_start": array([1743]),
        "text": array(['Søgur og frásagnir úr farnum tíðum við undirheitinum "Gásamóðir sigur frá" (Les Contes de ma Mère l’Oye)'], dtype=object)
    }
}
```

```json
{
    "context": 'Trøllakampar (frøðiheiti Asplenium) hoyra til tann bólkin av plantum, ið verður kallaður blómuleysar plantur. Tað finnast 20.000 sløg av trøllakampum í heiminum, og er hetta slagríkasta fylki, aftaná fylkið við blómuplantum, ið telur 250.000 sløg. Flestu sløgini av trøllakampum finnast í tropunum og trívast best har vátt er. Trøllakampar verða mettir at vera "primitivt" plantuslag, ið er nær í ætt við upprunaplanturnar. Teir hava ikki blómur og seta ikki fræ, men nørast við grókornum, ið hjá summum trøllakampum sita í gróhópum aftanfyri á blaðnum, vardir av einum skjøldri, sum opnar seg, tá grókornini eru búgvin, so at tey kunnu spjaðast. Hjá øðrum sita teir á blaðkantinum, sum er rullaður inneftir, so leingi grókornini ikki eru búgvin. \n\nSummi trøllakampasløg hava tvey sløg av bløðum, eitt slag ið er “sterilt” og eitt sum er “fertilt”. Tað “fertila” blaðið kann hjá summum sløgum vera heilt ymiskt frá tí “sterila”. Trøllakampur kann hava grókorn í milliónatali, men bert fáar nýggjar plantur koma burturúr. Bløðini hava ymiskt skap. Tey kunnu verða innskorin eina, tvær og fleiri ferðir ella als ikki innskorin. Við sínum sermerkta vakstrarlagi líkist trøllakampur, áður enn hann er fullvaksin, einum fiólhøvdi ella tí evsta á fiólini.\n\nÚtbreiðsla\n\nTrøllakampar vóru nógv vanligari í Føroyum, áðrenn fólk settu búgv her. Hetta prógva sákornskanningar. Vøksturin í Føroyum er sum heild ávirkaður av seyðabiti, og hevur hann verið tað, síðan fólk settu búgv her. Seyðurin legðist beinanvegin eftir tí fruktagóða gróðri, sum landið var avvaksið við. Hesin gróðurin hvarv eftir stuttari tíð og broyttist til tættbitna gróðurin, sum vit kenna í dag.  Sáðkornskanningar vísa, at trøllakampar sum heild fóru nógv aftur aftan á landnám. Teir eru av elstu plantusløgum á jørð og vuksu her fyri meira enn 300 mió árum síðan. Í koltíðini vuksu trøllakampur, javni og bjølluvísa sum stórir skógir.\n\nIkki allastaðni er seyður sloppin framat at bíta. Tí sæst enn tann mest upprunaligi gróðurin í gjáum og bakkum, har seyður ikki er sloppin framat. Her er gróðurin stórur og fjølbroyttur, og kanningar bera prógv um, at hann hevur verið støðugur í langa tíð av teirri orsøk, at seyður og fólk ikki sluppu framat. Av teimum trøllakampum, ið eru vanligir í Føroyum, eru fyrst og fremst tann stórvaksni trøllakalskampurin, tann heldur fínari mjúki kvennkampurin og dimmgrøni ekstur blóðkampurin. Hesir trøllkampar eru nógv vanligari í londunum sunnan fyri enn norðan fyri okkum.\n\nFleiri sløg av trøllakampum finnast í brattlendi. Lættast er at fáa eyga á tann stórvaksna trøllakallskampin og tann næstan líka stórvaksna mjúka kvennkampin. Sáðkornskanningar hava víst, at útbreiðslan av trøllakampum minkaði ógvuliga nógv, tá ið fólk settu búgv í Føroyum og høvdu húsdjór síni við sær.\n\nFimtan sløg av trøllakampum finnast í Føroyum. Flestu av teimum dámar best at vaksa í klettarivum, har vátt og skuggi er - men eisini í grýtutum lendi, brattlendi og gjáum. Ein tann mest vanligi trøllakampurin í Føroyum er fínur klettakampur, meðan svartur trøllakampur og strálhærdur trøllakampur eru sera sjáldsamir og bert finnast á einum stað. \n\nÍ 2007 varð nýtt trøllakampaslag funnið í brattlendi í Norðuroyggjum. Hetta er tungutrøllakampur (Asplenium scolopendrium). Hesin trøllakampur er eisini sjáldsamur í hinum Norðurlondunum.\n\nKelda\n Stamps.fo\n\nSí eisini\n Plantulívið í Føroyum\n\nPlantur í Føroyum\nPlantur',
    "question": 'Hvussu mong trøllakamps sløg eru til í Føroyum?',
    "answers": {
        "answer_start": array([2782]),
        "text": array(['Fimtan'], dtype=object)
    }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 4
- Prefix prompt:

  ```text
  Hetta eru tekstir saman við spurningum og svar.
  ```

- Base prompt template:

  ```text
  Tekstur: {text}
  Spurningur: {question}
  Svara við í mesta lagi trimum orðum: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Tekstur: {text}

  Svara hesum spurninginum um tekstin uppiyvir við í mesta lagi trimum orðum.

  Spurningur: {question}
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset multi-wiki-qa-fo
```

## Knowledge

### Faroese Semantic Relations

This dataset was published in [this paper](https://doi.org/10.63317/4u4i99hc8co8)
and tests knowledge of Faroese semantic relations. Each sample presents a Faroese
word, and the model has to pick the word's antonym from six options: the true antonym
and five randomly sampled unrelated words.

The original full dataset consists of 1,131 samples. We use a 348 / 87 / 696 split for
training, validation and testing, respectively (so 1,131 samples used in total),
following the ratio of the standard 1,024 / 256 / 2,048 split.

Here are a few examples from the training split:

```json
{
  "text": "Hvat er andheitið hjá orðinum 'binda'?\nSvarmøguleikar:\na. toppast\nb. ájátta\nc. korta\nd. loysa\ne. kopra\nf. upphugsa",
  "label": "d"
}
```

```json
{
  "text": "Hvat er andheitið hjá orðinum 'heiðinskapur'?\nSvarmøguleikar:\na. heilagleiki\nb. reyðrósin\nc. útstova\nd. jarðarhvalur\ne. siðaarvur\nf. illveðursfuglur",
  "label": "a"
}
```

```json
{
  "text": "Hvat er andheitið hjá orðinum 'heiðurligur'?\nSvarmøguleikar:\na. krossutur\nb. sipligur\nc. lakbleikur\nd. asiatiskur\ne. tjóvskur\nf. vatndruknaður",
  "label": "e"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  Hetta eru fleirvalsspurningar (við svarum).
  ```

- Base prompt template:

  ```text
  Spurningur: Hvat er andheitið hjá orðinum '{word}'?
  Svarmøguleikar:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}
  e. {option_e}
  f. {option_f}
  Svar: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Spurningur: Hvat er andheitið hjá orðinum '{word}'?
  Svarmøguleikar:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}
  e. {option_e}
  f. {option_f}

  Svara spurninginum omanfyri við 'a', 'b', 'c', 'd', 'e' ella 'f', og ongum øðrum.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset faroese-semantic-relations
```

### Faroese Metaphorical Explanations

This dataset was published in [this paper](https://doi.org/10.63317/4u4i99hc8co8)
and tests comprehension of Faroese idioms. Each sample presents a Faroese
idiomatic expression, and the model has to pick the correct explanation of its meaning
from four options: the correct explanation and three distractors.

The original full dataset consists of 457 samples. We use a 140 / 35 / 282 split for
training, validation and testing, respectively (so 457 samples used in total),
following the ratio of the standard 1,024 / 256 / 2,048 split.

Here are a few examples from the training split:

```json
{
  "text": "Hvat merkir orðafellið 'alt tað, ið lá og gruggaði teirra millum'?\nSvarmøguleikar:\na. tey aftastu í raðnum\nb. verður harðari av sær\nc. varð illa við, datt burtur í einki\nd. ið teir vóru ósamdir um",
  "label": "d"
}
```

```json
{
  "text": "Hvat merkir orðafellið 'sálmarnir eru ljósdæmdir'?\nSvarmøguleikar:\na. ljósir\nb. stórar\nc. lúgva\nd. liggur stutt",
  "label": "a"
}
```

```json
{
  "text": "Hvat merkir orðafellið 'seta ( koma) í botn'?\nSvarmøguleikar:\na. vera grimur á at líta, lúnast, gronast\nb. hevur rent seg fastan, er komin í kløtur\nc. verða fastur í botni; renna seg fastan og ikki koma longri; við snøri\nd. hálur um at halda, óálítandi, svikaligur",
  "label": "c"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  Hetta eru fleirvalsspurningar (við svarum).
  ```

- Base prompt template:

  ```text
  Spurningur: Hvat merkir orðafellið '{idiom}'?
  Svarmøguleikar:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}
  Svar: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Spurningur: Hvat merkir orðafellið '{idiom}'?
  Svarmøguleikar:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}

  Svara spurninginum omanfyri við 'a', 'b', 'c' ella 'd', og ongum øðrum.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset faroese-metaphorical-explanations
```

## Grammatical Error Detection

### Unofficial: GerLangMod-fo

This dataset is based on the [GerLangMod](https://github.com/noahmanu/gerlangmod)
collection and derived from the Faroese Universal Dependencies treebank. Assuming UD
annotations are accurate and sentences are well-formed, the dataset contains permuted
versions of these UD sentences where half of the verbs have been misplaced within their
phrase boundaries. Noun-headed groups of tokens are treated as impermeable units so
misplaced verbs cannot split them up, and no verb can be placed in the first position of
the first phrase of each sentence to avoid creating correct polar question syntax.

The original dataset consists of 2,809 samples derived from the
[UD_Faroese-FarPaHC](https://github.com/UniversalDependencies/UD_Faroese-FarPaHC) and
[UD_Faroese-OFT](https://github.com/UniversalDependencies/UD_Faroese-OFT) treebanks. We
use a sample of 1,024 / 256 / 2,048 of these for training, validation and testing,
respectively.

Here are a few examples from the training split:

```json
{
  "tokens": ["nei", "til", "tess", "eri", "eg", "komin", "at", "hesum", "tíma"],
  "labels": ["O", "O", "O", "O", "O", "O", "O", "O", "O"]
}
```

```json
{
  "tokens": ["landið", "limur", "í", "bretska", "samveldinum", "er"],
  "labels": ["O", "O", "O", "O", "O", "B-ERR"]
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 8
- Prefix prompt:

  ```text
  Niðanfyri eru setningar og JSON orðabøkur við málvillum, ið eru í givnu setningunni.
  ```

- Base prompt template:

  ```text
  Setning: {text}
  Málvillur: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Setning: {text}

  Kenn aftur málvillurnar í setningunni. Tú skalt prenta hetta sum ein JSON orðabók við lyklinum 'villa'. Virðið skal vera listi yvir rangt sett orð, beint sum tey síggjast í setningunni.
  ```

- Label mapping:
  - `B-ERR` ➡️ `villa`
  - `I-ERR` ➡️ `villa`

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset gerlangmod-fo
```

## Grammatical Error Correction

### Faroese Grammatical Correctness

This dataset was published in [this paper](https://doi.org/10.63317/4u4i99hc8co8)
and consists of minimal pairs of an ungrammatical Faroese sentence and its
corrected version, compiled from high school essays. The model is given the
ungrammatical sentence and has to generate the corrected version, which is evaluated
against the reference correction.

The original full dataset consists of 6,628 minimal pairs. We use a 1,024 / 256 / 2,048
split for training, validation and testing, respectively, and the samples left over
after creating these splits are stored in a `full_train` split together with the
training samples.

Here are a few examples from the training split:

```json
{
  "text": "Suðurstatirnir høvdu 9 mió. Íbúgvar, harav vóru 3,5 mió. Trælir.",
  "target_text": "Suðurstatirnir høvdu níggju mió. íbúgvar - harímillum 3,5 mió. trælir"
}
```

```json
{
  "text": "Kvinnur ið gista sleppa at fáa gratis sálarfrøðing.",
  "target_text": "Kvinnur, ið gista, sleppa ókeypis til sálarfrøðing."
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  Hetta eru setningar við málvillum og teirra rættaðu útgávur.
  ```

- Base prompt template:

  ```text
  Setningur: {text}
  Rættaður setningur: {target_text}
  ```

- Instruction-tuned prompt template:

  ```text
  Setningur: {text}

  Rætta málvillurnar í setninginum og skriva rættaða setningin, og einki annað.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset faroese-grammatical-correctness
```

## Logical Reasoning

### ZebraPuzzleEasy-fo

This dataset was published in [this paper](https://doi.org/10.48550/arXiv.2511.03553)
and consists of logic grid puzzles (also known as Einstein's riddles or Zebra puzzles),
where the task is to determine which attributes belong to which house based on a set of
clues. This is the easy variant with 2 houses and 3 attribute categories.

The original full dataset consists of 128 / 128 / 1,024 samples for training, validation
and testing, respectively (so 1,280 samples used in total). We use the same splits.

Here are a few examples from the training split:

```json
{
  "text": "Ein røð av húsum eru talmerkt frá 1 til 2 frá vinstru til høgru.\n\nÍ hvørjum einastu húsum býr ein persónur, sum hevur ein einstakan eginleika úr hvørjum einasta flokki, sum stendur niðanfyri:\n\nTjóðskapir: Frakland og Niðurlond.\nFrítíðarítriv: hekla og tennis.\nYndisfruktir: appilsin og skógarjarðber.\n\nHarumframt vita vit fylgjandi:\n\n\n\n1. Fraklendingurin býr til vinstru fyri niðurlendingin.\n2. Persónurin, sum hevur masterútbúgving í støddfrøði, eigur ikki ein kaktus.\n3. Persónurin, sum spælir tennis, elskar appilsinir.\n4. Fraklendingurin býr við síðuna av persóninum, sum spælir gittar.\n5. Persónurin við brillum hevur súkklu.\n6. Persónurin við einari systur býr í húsi nummar 2.\n7. Persónurin, sum elskar appilsinir, spælir telduspøl.\n8. Persónurin, sum elskar appilsinir, býr ikki í húsi nummar 1.",
  "target_text": {
    "object_1": ["Frakland", "hekla", "skógarjarðber"],
    "object_2": ["Niðurlond", "tennis", "appilsin"]
  }
}
```

```json
{
  "text": "Ein røð av húsum eru talmerkt frá 1 til 2 frá vinstru til høgru.\n\nÍ hvørjum einastu húsum býr ein persónur, sum hevur ein einstakan eginleika úr hvørjum einasta flokki, sum stendur niðanfyri:\n\nTjóðskapir: Noreg og Ísland.\nArbeiði: lærari og sjúkrasystir.\nYndisbókasjangrur: brotsskaldsøgu og yrkisbókmentir.\n\nHarumframt vita vit fylgjandi:\n\n\n\n1. Sjúkrasysturin býr við síðuna av persóninum við súkklu.\n2. Fleiri av húsunum hava grøna hurðar.\n3. Tað er stuttligt at loysa gátur.\n4. Persónurin, sum spælir gittar, býr ikki í húsi nummar 2.\n5. Íslendingurin býr til høgru fyri sjúkrasysturin.\n6. Norðmaðurin er góður vinur við persónin við brillum.\n7. Sjúkrasysturin býr til vinstru fyri brotsskaldsøgulesaran.",
  "target_text": {
    "object_1": ["Noreg", "sjúkrasystir", "yrkisbókmentir"],
    "object_2": ["Ísland", "lærari", "brotsskaldsøgu"]
  }
}
```

```json
{
  "text": "Ein røð av húsum eru talmerkt frá 1 til 2 frá vinstru til høgru.\n\nÍ hvørjum einastu húsum býr ein persónur, sum hevur ein einstakan eginleika úr hvørjum einasta flokki, sum stendur niðanfyri:\n\nArbeiði: handilshjálpari og ritbúnaðarverkfrøðingur.\nYndisbókasjangrur: ræðuskaldsøgur og yrkingar.\nFrítíðarítriv: klintring og máling.\n\nHarumframt vita vit fylgjandi:\n\n\n\n1. Persónurin, sum málar, veit, at sild er fiskur.\n2. Ritbúnaðarverkfrøðingurin klintrar.\n3. Yrkingalesarin er góður vinur við persónin, sum ofta siglir.\n4. Persónurin, sum hyggur eftir skíðhoppi, býr í húsi nummar 1.\n5. Handilshjálparin býr til vinstru fyri ræðuskaldsøgulesaran.\n6. Yrkingalesarin býr við síðuna av persóninum við einum kelidjóri, sum er gamalt fyri sítt slag.\n7. Persónurin, sum málar, býr við síðuna av persóninum, sum ikki eigur ein kaktus.",
  "target_text": {
    "object_1": ["handilshjálpari", "yrkingar", "máling"],
    "object_2": ["ritbúnaðarverkfrøðingur", "ræðuskaldsøgur", "klintring"]
  }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 8
- Prefix prompt: (empty)
- Instruction prompt:

  ```text
  Her er ein gáta:
  <riddle>
  {text}
  </riddle>
  Hvør hevur hvørjar eginleikar og býr í hvørjum húsum?

  Vinarliga gev títt svar sum JSON dictionary. Hvør key skal vera object_X har X er húsanummarið. Hvør value skal vera ein listi við eginleikum úr áðurnevndu flokkunum, sum tilhoyra persóninum í húsi nr. X.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset zebra-puzzles-easy-fo
```

### Unofficial: ZebraPuzzleHard-fo

This dataset was published in [this paper](https://doi.org/10.48550/arXiv.2511.03553)
and consists of logic grid puzzles (also known as Einstein's riddles or Zebra puzzles),
where the task is to determine which attributes belong to which house based on a set of
clues. This is the hard variant with 4 houses and 5 attribute categories.

The original full dataset consists of 128 / 128 / 1,024 samples for training, validation
and testing, respectively (so 1,280 samples used in total). We use the same splits.

Here are a few examples from the training split:

```json
{
  "text": "Ein røð av húsum eru talmerkt frá 1 til 4 frá vinstru til høgru.\n\nÍ hvørjum einastu húsum býr ein persónur, sum hevur ein einstakan eginleika úr hvørjum einasta flokki, sum stendur niðanfyri:\n\nTjóðskapir: Bretland, Italia, Noreg og Svøríki.\nArbeiði: bakari, kirkjutænari, løgreglumaður og sjúkrasystir.\nKelidjór: kanin, ketta, snigil og undulát.\nDrikkur: djús, kaffi, mjólk og te.\nYndisfruktir: banan, skógarjarðber, sólber og súrepli.\n\nHarumframt vita vit fylgjandi:\n\n\n\n1. Kanineigarin og kaffidrekkarin búgva við 2 húsum ímillum sín.\n2. Fleiri av húsunum hava grøna hurðar.\n3. Norðmaðurin býr ikki millum bretan og djúsdrekkaran, og tey eru trý ymisk fólk.\n4. Sjúkrasysturin eigur ikki kettu.\n5. Tað eru eini hús millum sjúkrasysturin og kaffidrekkaran.\n6. Øll húsini hava stór vindeygu.\n7. Mjólkardrekkarin býr millum kanineigaran og persónin, sum elskar súrepli.\n8. Norðmaðurin er ikki kirkjutænari.\n9. Persónurin við brillum býr ikki í húsi nummar 1.\n10. Løgreglumaðurin býr í húsi nummar 2.\n11. Kanineigarin hevur reytt hár.\n12. Kaffidrekkarin dámar ikki bananir.\n13. Italiumaðurin býr til høgru fyri unduláteigaran.\n14. Bretin býr ikki millum mjólkardrekkaran og persónin, sum elskar bananir,, og tey eru trý ymisk fólk.\n15. Persónurin, sum elskar sólber, býr til vinstru fyri persónin, sum elskar skógarjarðber.\n16. Svenskarin býr beint til høgru fyri persónin, sum elskar bananir.\n17. Kirkjutænarin býr til høgru fyri unduláteigaran.\n18. Persónurin við súkklu býr ikki í húsi nummar 1.",
  "target_text": {
    "object_1": ["Noreg", "bakari", "undulát", "kaffi", "súrepli"],
    "object_2": ["Italia", "løgreglumaður", "ketta", "djús", "banan"],
    "object_3": ["Svøríki", "sjúkrasystir", "snigil", "mjólk", "sólber"],
    "object_4": ["Bretland", "kirkjutænari", "kanin", "te", "skógarjarðber"]
  }
}
```

```json
{
  "text": "Ein røð av húsum eru talmerkt frá 1 til 4 frá vinstru til høgru.\n\nÍ hvørjum einastu húsum býr ein persónur, sum hevur ein einstakan eginleika úr hvørjum einasta flokki, sum stendur niðanfyri:\n\nTjóðskapir: Bretland, Italia, Lettland og Noreg.\nArbeiði: handilshjálpari, kirkjutænari, lærari og løgreglumaður.\nYndisbókasjangrur: fantasi, romantiskar skaldsøgur, yrkingar og yrkisbókmentir.\nFrítíðarítriv: fótbóltur, hekla, klintring og máling.\nYndisfruktir: appilsin, jarðber, skógarjarðber og súrepli.\n\nHarumframt vita vit fylgjandi:\n\n\n\n1. Bretin býr beint til vinstru fyri løgreglumannin.\n2. Norðmaðurin býr ikki millum læraran og persónin, sum klintrar, og tey eru trý ymisk fólk.\n3. Yrkingalesarin býr beint til vinstru fyri persónin, sum heklar.\n4. Persónurin, sum málar, hevur eina systur.\n5. Italiumaðurin býr beint til vinstru fyri yrkingalesaran.\n6. Kirkjutænarin býr við síðuna av persóninum, sum heklar.\n7. Persónurin við reyðum hári heldur, at tann næstbesta fruktin er mango.\n8. Handilshjálparin elskar alisfrøði.\n9. Fantasilesarin dámar ikki appilsinir.\n10. Løgreglumaðurin og fantasilesarin búgva við 2 húsum ímillum sín.\n11. Persónurin, sum ikki eigur ein kaktus, býr í húsi nummar 2.\n12. Tað eru eini hús millum persónin, sum spælir fótbólt og persónin, sum elskar skógarjarðber.\n13. Norðmaðurin býr beint til vinstru fyri persónin, sum lesur romantiskar skaldsøgur.\n14. Persónurin, sum hyggur eftir skíðhoppi, býr í húsi nummar 4.\n15. Persónurin, sum klintrar, býr beint til høgru fyri persónin, sum elskar jarðber.\n16. Persónurin, sum málar, býr við síðuna av persóninum, sum klintrar.",
  "target_text": {
    "object_1": ["Noreg", "handilshjálpari", "fantasi", "fótbóltur", "súrepli"],
    "object_2": ["Italia", "lærari", "romantiskar skaldsøgur", "máling", "jarðber"],
    "object_3": ["Bretland", "kirkjutænari", "yrkingar", "klintring", "skógarjarðber"],
    "object_4": ["Lettland", "løgreglumaður", "yrkisbókmentir", "hekla", "appilsin"]
  }
}
```

```json
{
  "text": "Ein røð av húsum eru talmerkt frá 1 til 4 frá vinstru til høgru.\n\nÍ hvørjum einastu húsum býr ein persónur, sum hevur ein einstakan eginleika úr hvørjum einasta flokki, sum stendur niðanfyri:\n\nTjóðskapir: Lettland, Spania, Svøríki og Ísland.\nArbeiði: bakari, handilshjálpari, kirkjutænari og sjúkrasystir.\nDrikkur: kaffi, mjólk, smoothie og sodavatn.\nYndisbókasjangrur: romantiskar skaldsøgur, vísindaskaldsøgur, yrkingar og yrkisbókmentir.\nYndisfruktir: appilsin, banan, pera og súrepli.\n\nHarumframt vita vit fylgjandi:\n\n\n\n1. Yrkisbókmentalesarin býr í húsi nummar 3.\n2. Sodavatnsdrekkarin dámar ikki súrepli.\n3. Øll húsini hava stór vindeygu.\n4. Sólskipanin flytur seg við eini ferð á umleið 200 km/s um miðjuna á stjørnubreytini.\n5. Sjúkrasysturin er góður vinur við persónin við einum kelidjóri, sum er gamalt fyri sítt slag.\n6. Íslendingurin býr beint til vinstru fyri persónin, sum elskar appilsinir.\n7. Yrkingalesarin er góður vinur við persónin, sum hevur verið í Kanada.\n8. Spaniólin býr beint til vinstru fyri lettan.\n9. Persónurin, sum elskar bananir, og persónurin, sum elskar appilsinir, búgva við 2 húsum ímillum sín.\n10. Persónurin, sum elskar perur, býr við síðuna av persóninum, sum elskar appilsinir.\n11. Tað eru eini hús millum handilshjálparan og sjúkrasysturin.\n12. Kaffidrekkarin býr beint til vinstru fyri smoothiedrekkaran.\n13. Bakarin býr beint til vinstru fyri sodavatnsdrekkaran.\n14. Sjúkrasysturin og persónurin, sum elskar bananir, búgva við 2 húsum ímillum sín.\n15. Handilshjálparin býr við síðuna av yrkingalesaranum.\n16. Mjólkardrekkarin býr ikki við síðuna av persóninum, sum lesur romantiskar skaldsøgur,, og tey eru ikki sami persónur.\n17. Persónurin, sum elskar appilsinir, býr við síðuna av persóninum, sum hevur masterútbúgving í støddfrøði.",
  "target_text": {
    "object_1": ["Spania", "kirkjutænari", "mjólk", "yrkingar", "banan"],
    "object_2": [
      "Lettland",
      "handilshjálpari",
      "kaffi",
      "vísindaskaldsøgur",
      "súrepli"
    ],
    "object_3": ["Ísland", "bakari", "smoothie", "yrkisbókmentir", "pera"],
    "object_4": [
      "Svøríki",
      "sjúkrasystir",
      "sodavatn",
      "romantiskar skaldsøgur",
      "appilsin"
    ]
  }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 8
- Prefix prompt: (empty)
- Instruction prompt:

  ```text
  Her er ein gáta:
  <riddle>
  {text}
  </riddle>
  Hvør hevur hvørjar eginleikar og býr í hvørjum húsum?

  Vinarliga gev títt svar sum JSON dictionary. Hvør key skal vera object_X har X er húsanummarið. Hvør value skal vera ein listi við eginleikum úr áðurnevndu flokkunum, sum tilhoyra persóninum í húsi nr. X.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset zebra-puzzles-hard-fo
```

## Instruction-following

### MultiIFEval-fo

MultiIFEval-fo is part of the MultiIFEval benchmark spanning 305 languages. It is
generated by translating and localising the English IFEval dataset using a structured
LLM generation pipeline. For each target language, a randomly selected Wikipedia article
in that language provides contextual grounding to reduce hallucination and improve
cultural localisation. The pipeline preserves instruction_id_list values for
traceability to the original English samples, and retains kwargs keys with values
localised where appropriate, enabling programmatic constraint verification. The dataset
was published [here](https://huggingface.co/datasets/EuroEval/multi-ifeval-fo).

This dataset is part of the MultiIFEval benchmark introduced in
[this draft paper](https://raw.githubusercontent.com/alexandrainst/multi_ifeval/refs/heads/feat/add-paper/paper/acl_latex.tex).

We use the dataset as the test split, and do not include other splits, as we only
evaluate models zero-shot and the size is too small to warrant a validation set.

Here are a few examples from the test split:

```json
{
  "text": "Skriv eina samandrátt av Wikipedia síðuni \"https://fo.wikipedia.org/wiki/Føroyskt_mál\" við minst 200 orðum. Brúki eingar kommur og framhevja minst 3 partar, ið hava heiti, í Markdown-formati, til dømis *framhevda partur Partur 1*, *framhevda partur Partur 2*, *framhevda partur Partur 3*.",
  "target_text": {
    "instruction_id_list": [
      "punctuation:no_comma",
      "detectable_format:number_highlighted_sections",
      "length_constraints:number_words"
    ],
    "kwargs": [
      {},
      { "num_highlights": 3 },
      { "num_words": 200, "relation": "at least" }
    ]
  }
}
```

```json
{
  "text": "Eg planleggi eina ferð til Føroya og vil hava teg at skriva eina ferðaætlan til mín í Shakespeare-stíli. Tað er ikki loyvt at brúka kommur í tínum svari.",
  "target_text": {
    "instruction_id_list": ["punctuation:no_comma"],
    "kwargs": [{}]
  }
}
```

```json
{
  "text": "Ger eitt CV fyri ein nýggjan lesandi, ið søkir um sítt fyrsta starv. Syrg fyri at írokna minst 12 plásshaldarar í ferklammum, sum til dømis [Navn] ella [Adressa].",
  "target_text": {
    "instruction_id_list": ["detectable_content:number_placeholders"],
    "kwargs": [{ "num_placeholders": 12 }]
  }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 0
- No prefix prompt, as only instruction-tuned models are evaluated on this task.
- No base prompt template, as only instruction-tuned models are evaluated on this task.
- Instruction-tuned prompt template:

  ```text
  {text}
  ```

  I.e., we just use the instruction directly as the prompt.

You can evaluate a model on this dataset as follows:

```bash
euroeval --model <model-id> --dataset multi-ifeval-fo
```

## Hallucination Detection

### RAGTruth-fo

This dataset is a Faroese translation of the
[RAGTruth](https://aclanthology.org/2024.acl-long.585/) hallucination benchmark, which
contains retrieval-augmented generation (RAG) prompts together with model-generated
answers annotated for hallucinations. Rather than evaluating the correctness of the
generated answer, this task evaluates the degree to which the model hallucinates, i.e.,
generates tokens that are not grounded in the provided context.

The hallucination detection is performed using the
[LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect) library, which uses a
[transformer-based classifier](https://arxiv.org/abs/2605.02504) to predict
hallucination. See the
[hallucination detection task documentation](/tasks/hallucination-detection) for
details on the evaluation methodology.

Here are a few examples from the test split:

```json
{
  "prompt": "Leiðbeining:\nSkriv eina objektiva yvirlit um hesa lokale fyritøku, bert baserað á teimum givnu strukturerðu dátu í JSON-formatinum. Tú skalt inkludera upplýsingar og fevna um tær upplýsingar, ið eru nevndar í viðskiftafólkanna ummælum. Yvirlitið skal vera 100 - 200 orð. Ikki finna upp upplýsingar. Strukturerðar dátu:\n{'navn': \"Danny's Deli Bait & Tackle\", 'adressu': '4890 Carpinteria Ave', 'býur': 'Carpinteria', 'stat': 'CA', 'kategoriir': 'Restaurantar, Veiðu- & Fiskivørur, Deli, Ítróttavørur, Bilvøttur, Bilvasstur, Handil', 'tíðar': {'Mánadagur': '9:0-18:0', 'Týsdagur': '9:0-18:0', 'Mikudagur': '9:0-18:0', 'Hósdagur': '9:0-18:0', 'Fríggjadagur': '9:0-18:0', 'Leygardagur': '8:0-18:0', 'Sunnudagur': '9:0-17:0'}, 'eigenskaper': {'FyrisitingParkering': {'garasje': False, 'gøtug': None, 'valideraður': False, 'pláss': True, 'valet': False}, 'RestaurantarReservatiónir': False, 'UtandørSeting': True, 'WiFi': 'nei', 'RestaurantarTakaÚt': False, 'RestaurantarGottFyriBólkar': True, 'Musikk': None, 'Umhvørvi': {'romantiskt': False, 'intimt': False, 'turistiskt': False, 'hipster': False, 'divey': False, 'klassiskt': False, 'trendy': False, 'uppskalað': False, 'casual': True}}, 'fyritøku_stjørnur': 4.0, 'umráð_info': [{'umráð_stjørnur': 4.0, 'umráð_dato': '2022-01-18 03:05:40', 'umráð_tekstur': 'Fekk tveir sandvitsjar. Heitt pastrami á einum rullu. Eiginmaðurin elskaði tað. Eg fekk tað italienska, sum eisini var deiligt. Fer heilt sikkurt aftur. Stuðla lokale fyritøkum.'}, {'umráð_stjørnur': 5.0, 'umráð_dato': '2021-12-27 21:05:57', 'umráð_tekstur': \"Ó, mín. Um tú ikki hevur roynt pastrami ella kalkun ella tri tip á Danny's, so hevur tú ikki havt ein av bestu sandvitsjunum á jørðini enn! Teir eru fantað!!!!!\"}, {'umráð_stjørnur': 5.0, 'umráð_dato': '2021-09-12 02:53:51', 'umráð_tekstur': \"BESTU sandvitsjarnar uttan frills, gjørdar av frálíkum starvsfólki! Italienska sandvitsjan var góð MEN tunfiskurin er ÓHEIMSKUR! Allur hvítur kjøt Albacore og teir spara ikki á kjøtinum! A pluss vøtting!!\"}]}\nYvirlit:"
}
```

```json
{
  "prompt": "Vegleiðing:\nSkriv eina objektiva yvirlit um hesa lokale fyritøku, bert baserað á teimum strukturerðu upplýsingunum í JSON-formati. Tú skalt innleiða upplýsingar og fevna um tær upplýsingar, sum eru nevndar í viðskiftafólkini' umrøðum. Yvirlitið skal vera 100 - 200 orð. Ikki finna upp upplýsingar. Strukturerðar upplýsingar:\n{'navn': 'Ming Dynasty Restaurant', 'adress': '290 Storke Rd, Ste G', 'býur': 'Goleta', 'stat': 'CA', 'kategorier': 'Restaurantar, Mongolsk, Kinesisk', 'tíðar': {'Mánadagur': '11:0-21:30', 'Týsdagur': '11:0-21:30', 'Hósdagur': '11:0-21:30', 'Fríggjadagur': '11:0-22:0', 'Leygardagur': '11:30-22:0', 'Sunnudagur': '11:30-21:30'}, 'eiginleikar': {'FyrisøgnParkering': {'garasje': True, 'gøtu': False, 'validerað': True, 'pláss': True, 'valet': False}, 'RestaurantarBókanir': True, 'UtanduraSetur': False, 'WiFi': 'nei', 'RestaurantarTakaÚt': True, 'RestaurantarGottFyrirGrupper': True, 'Músik': None, 'Umhvørvi': {'romantisk': False, 'intim': False, 'turistisk': False, 'hipster': False, 'divey': False, 'klassisk': False, 'trendy': False, 'upscale': False, 'casual': True}}, 'fyritøka_stjørnur': 3.0, 'umrøðum_upplýsingar': [{'umrøðu_stjørnur': 1.0, 'umrøðu_dato': '2019-09-24 04:12:09', 'umrøðu_tekstur': 'Havi verið her nakrar ferðir, tí tað eru ikki nógv kinesisk mat í býnum. Maturin var yvirhøvur saltur, men ikki so ringur sum mandarin palasið á la cumbre. Maturin var eisini nokkso oljufullur, men okay fyri einaferð í millum. Var við at passa á gomlu þjónustuna, sum roynir at fáa teg at bíleggja dýra rætt. Vit bleivum sviknir einaferð og endaðu við at bíleggja ristaðan anda, men vit vildu bara hava eina skál av nudlum í fyrstu atløgu. Aldri fara aftur!'}, {'umrøðu_stjørnur': 5.0, 'umrøðu_dato': '2019-08-31 21:47:01', 'umrøðu_tekstur': \"Besti kinesiski matur og buffet í býnum. Ein breiður valmøguleiki, allir sera góðir. Gott tænastu. At vera stuttligt, ein eting uppliving, eg havi ikki havt aðrastaðni. Teir verða saknað.\"}, {'umrøðu_stjørnur': 5.0, 'umrøðu_dato': '2019-08-27 02:38:00', 'umrøðu_tekstur': 'Bara havt døgurða her við nøkrum vinum og familju. Tænastan var frálík. Maturin var fantastiskt. Eg havi havt buffetina og eg hevði nógvar valmøguleikar. Mikið syrgilig, at hetta staðið er at loka skjótt. Havt elskað at hava nógv fleiri góðar tíðir her. Tú verður saknað.'}]}\nYvirlit:"
}
```

```json
{
  "prompt": "Svar stutt við hesi spurning:\nmunurin millum ein adverbialsetning og ein adjektivsetning\nHugsa um, at svarið títt skal vera strengt grundað á hesar tríggjar tekstir:\ntekstur 1: Ein adverbialsetning er ein avhengilig setning, sum broytir ein sagn, adjektiv ella aðra adverb. Hon broytir vanliga sagnina. Adverbialsetningar verða settar í gongd við undirordnaðar samordningar, sum fevna um eftir, sjálvt um, sum, sum um, áðrenn, tí, um, síðani, so at, enn, sjálvt um, uttan, inntil, tá, har, og meðan.\n\ntekstur 2: Partar av Setninginum - Adjektiv, Adverb, og Noun Setningar. Adjektivsetningin verður brúkt til at broyta eitt nafn ella eitt fornafn. Hon byrjar við einum relatívum fornafn (hvor, hvat, hvønn, hvør, og tað) ella einari undirordnaðari samordning (tá og har). Tað eru einastu orðin, sum kunnu verða brúkt til at seta ein adjektivsetning í gongd.\n\ntekstur 3: Adjektivsetningar. Adjektivsetningar eru avhengiligar setningar, sum broyta nøvn ella fornavn. Líkandi sum adverbialsetningar, skulu næmingar, sum royna at finna adjektivsetningar, royna at avdúka, hvørjar spurningar setningurin í spurningum svarar.\n\nUm tekstirnir ikki innihalda neyðuga upplýsingarnar til at svara spurninginum, vinarliga svara við: \"Ómøguligt at svara út frá givna tekstinum.\"\noutput:"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information):

- Number of few-shot examples: 0 (zero-shot only)
- Instruction prompt:

  ```text
  {prompt}
  ```

  I.e., we just use the instruction directly as the prompt.

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset ragtruth-fo
```

## Topic Classification

### Unofficial: FoBCoMP

[FoBCoMP](https://arxiv.org/abs/2510.00810) (Kunz et al., 2025, “Family Matters”)
is a Faroese benchmark built on news articles from the corpus introduced by Debess et
al. (2024), described in [“Good or Bad News?”](https://aclanthology.org/2024.lrec-main.690/).
It is licensed under CC BY-NC-SA 4.0. This adaptation converts the source
`topic_classification` pairs into a pairwise choice task: each article is presented
with two candidate topics and the label identifies the correct option. Candidate
options vary between examples; this is not classification over a fixed topic inventory.

The source is pinned to revision
`21845aa544fd3a9cd6f05a5ba9e4cb5e723365c8`. The source's 234 pairs cover 140
distinct articles. Articles are grouped by identical text before splitting; each
complete article group goes to either training or test,
never both. The resulting split contains 32 training pairs and 202 test pairs, providing
training examples for few-shot prompting. There is no validation split.

The generic multiple-choice task uses Matthews correlation coefficient (MCC) as its
primary metric and accuracy as a secondary metric. It uses five-shot prompting by
default, with answer labels `a` and `b`. Bootstrap resampling uses the framework
default. This pairwise-choice evaluation does not reproduce FoBCoMP's original
perplexity evaluation. Repeated article pairs remain dependent observations.

Here are three examples from the training split:

```json
{
  "text": "Greinin: 53 tilburðir aftrat Smittutalið ger aftur eitt kvink uppeftir, og í gjár vórðu 53 tilburðir av koronu staðfestir. Í løtuni eru 389 smittað í Føroyum. Í gjár vóru 53 nýggir tilburðir staðfestir, vísa nýggjastu tølini hjá landslæknanum. Landslæknin hevur verið í sambandi við øll tey smittaðu. 2423 kanningar vóru gjørdar seinasta døgnið. Í løtuni eru 389 smittað, sjey eru innløgd, og 13 eru deyð við koronu í Føroyum.\n\nHvat er evnið í hesi grein?\nEvni:\na. heilsa\nb. tøkni",
  "label": "a"
}
```

```json
{
  "text": "Greinin: Avlýsa dyst í bestu mansdeildini orsakað av koronu Dysturin millum Neistan og VÍF, sum skuldi vera í kvøld, er útsettur. Dysturin í Burn deildini millum Neistan og VÍF, sum skuldi vera í kvøld klokkan 20, er útsettur. Orsøkin er sum so nógv annað í hesum døgum, korona. Hesum boðar Hondbóltssambandið frá seinnapartin. VÍF og Neistin liggja ávikavist á triðja og fjórða plássið við 10 og 8 stigum aftaná níggju dystir. Seinast liðini hittust var í Vestmanna 17. oktober, og tá vann Neistin 30-26.\n\nHvat er evnið í hesi grein?\nEvni:\na. heilsa\nb. tøkni",
  "label": "a"
}
```

```json
{
  "text": "Greinin: Jólatrøini í Nes kommunu verða tendrað leygardagin Haldið verður við kommunuskrivstovuna á Toftum kl. 15.30 Leygardagin 27. november kl. 15.30 verða jólatrøini hjá Nes kommunu tendraði. Haldið verður við kommunuskrivstovuna á Toftum kl. 15.30, har Ingrid Hansen fer at røða og tendra jólatræið. Hornorkestrið hjá Nes sóknar Musikkfelag luttekur. Orsakað av korona/smittuvandanum vórðu jólapakkar býttir út til børnini í Barnagarðinum, Frítíðarskúlanum og í skúlanum fríggjadagin.\n\nHvat er evnið í hesi grein?\nEvni:\na. lýsing av tiltaki\nb. kriminalitetur og rættur",
  "label": "a"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information):

- Number of few-shot examples: 5 (the generic multiple-choice default)
- Prefix prompt:

  ```text
  Hetta eru fleirvalsspurningar (við svarum).
  ```

- Base prompt template:

  ```text
  {text}
  Svar: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Vel evnið, ið lýsir greinini best, við at svara við a ella b.

  {text}
  ```

- Label mapping: `a` ➡️ `a`, `b` ➡️ `b`; the correct topic determines the label.

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset fobcomp
```

## Translation Preference

### Unofficial: FoBlimp Translation Preference

[FoBlimp](https://huggingface.co/datasets/jekunz/FoBLiMP) is a Faroese benchmark of
human-rated better and worse translations, released under CC BY-SA 4.0. It is described
by [Kunz et al. (2025), *Family Matters: Language Transfer and Merging for Adapting
Small LLMs to Faroese*](https://arxiv.org/abs/2510.00810). Translation preference pairs
are sourced from that dataset; English source sentences are not included. Candidate order
is randomised deterministically and the label identifies the better candidate. All 680
source rows and original `pair_id` indices are retained, including repeated pairs. Rows
connected by any repeated candidate (including repetitions across the correct and wrong
columns) are assigned together to avoid candidate-text leakage. Repeated examples are not
independent observations.

The grouped split has 64 training and 616 test examples, with no validation split. The
requested 64-row training size is achieved without separating connected candidate groups.
The dataset is unofficial and supports generative models: base,
instruction-tuned, and reasoning. Matthews correlation coefficient (MCC), ranging from
-100% to +100%, is the primary metric; accuracy is secondary. This is source-unconditioned
preference prediction, not translation generation and not a substitute for the original
perplexity evaluation. The translation pairs originate from
[Scalvini et al. (2025), *Rethinking Low-Resource MT*](https://aclanthology.org/2025.nodalida-1.62/).

Three examples from the training split:

```json
{
  "text": "Hvør týðing er best? Vel tað alternativið, sum er best týtt.\na. \"Eg haldi, at tey fara helst at vera sera varin í framtíðini.\"\nb. ðað er ikki vist, at tey fóru at vera varin, tá ið tey fóru víðari.",
  "label": "a"
}
```

```json
{
  "text": "Hvør týðing er best? Vel tað alternativið, sum er best týtt.\na. ðað er ikki vist, at tey fóru at vera varin, tá ið tey fóru víðari.\nb. Eg haldi, at tey fara at vera sera varin framyvir.",
  "label": "b"
}
```

```json
{
  "text": "Hvør týðing er best? Vel tað alternativið, sum er best týtt.\na. Eg haldi, at tey fara helst at vera sera varin framyvir.\nb. ðað er ikki vist, at tey fóru at vera varin, tá ið tey fóru víðari.",
  "label": "a"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  Hetta eru fleirvalsspurningar (við svarum).
  ```

- Base prompt template:

  ```text
  Spurningur: {text}
  Svar: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Spurningur: {text}

  Svara spurninginum omanfyri við {labels_str}, og ongum øðrum.
  ```

- Label mapping: `a` ➡️ `a`, `b` ➡️ `b`; the better candidate determines the label.
- Log-probability scoring when available, with generation as the fallback.

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset foblimp-translation-preference
```

## Translation

### FLORES+ English to Faroese

This dataset is part of the FLORES+ benchmark, maintained by the Open Language Data
Initiative (OLDI), which extends the original FLORES-200 dataset. It consists of
sentences sampled from English Wikimedia articles (Wikinews, Wikijunior and Wikivoyage)
and professionally translated into each language, with every sentence translated in a
multi-way parallel fashion.

We use 128 / 256 / 1,012 samples for the training, validation and test splits,
respectively. The training and validation splits are sampled from the FLORES+ `dev`
split, and the test split is the entire FLORES+ `devtest` split.

We use the English-to-Faroese direction, where the source text is in English and the
target text is in Faroese.

Here are a few examples from the training split:

```json
{
  "text": "Given how remote many of the pueblos are, you won't be able to find a significant amount of nightlife without traveling to Albuquerque or Santa Fe.",
  "target_text": "So fjarskotnar, sum nógvar av indiánabygdunum eru, verður ringt at finna nakað serligt náttarlív, uttan at ferðast til Albuquerque ella Santa Fe."
}
```

```json
{
  "text": "For instance, children who identify with a racial minority that is stereotyped as not doing well in school tend to not do well in school once they learn about the stereotype associated with their race.",
  "target_text": "T.d. tykist tað, at børn, sum kenna seg sum ein rasuminniluta, sum vanliga verður uppfataður sum ein, ið ikki klárar seg væl í skúlanum, ikki klára seg væl í skúlanum, tá ið tey læra um hesa hugmynd av rasu síni."
}
```

```json
{
  "text": "It's compacted snow with crevasses filled in and marked by flags. It can only be traveled by specialized tractors, hauling sleds with fuel and supplies.",
  "target_text": "Tað er samantrýstur kavi við djúpum sprekkum, ið eru fyltar og markeraðar við fløggum. Tað einasta, ið kann ferðast á tí eru sergjørdir traktorar, ið hála sletur við brennievni og útgerð."
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are English texts with corresponding Faroese translations.
  ```

- Base prompt template:

  ```text
  English text: {text}
  Faroese translation: {target_text}
  ```

- Instruction-tuned prompt template:

  ```text
  English text: {text}

  Translate the above text into Faroese.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset flores-en-fo
```

### Unofficial: FLORES+ Faroese to English

This dataset is part of the FLORES+ benchmark, maintained by the Open Language Data
Initiative (OLDI), which extends the original FLORES-200 dataset. It consists of
sentences sampled from English Wikimedia articles (Wikinews, Wikijunior and Wikivoyage)
and professionally translated into each language, with every sentence translated in a
multi-way parallel fashion.

We use 128 / 256 / 1,012 samples for the training, validation and test splits,
respectively. The training and validation splits are sampled from the FLORES+ `dev`
split, and the test split is the entire FLORES+ `devtest` split.

We use the Faroese-to-English direction, where the source text is in Faroese and the
target text is in English.

Here are a few examples from the training split:

```json
{
  "text": "So fjarskotnar, sum nógvar av indiánabygdunum eru, verður ringt at finna nakað serligt náttarlív, uttan at ferðast til Albuquerque ella Santa Fe.",
  "target_text": "Given how remote many of the pueblos are, you won't be able to find a significant amount of nightlife without traveling to Albuquerque or Santa Fe."
}
```

```json
{
  "text": "T.d. tykist tað, at børn, sum kenna seg sum ein rasuminniluta, sum vanliga verður uppfataður sum ein, ið ikki klárar seg væl í skúlanum, ikki klára seg væl í skúlanum, tá ið tey læra um hesa hugmynd av rasu síni.",
  "target_text": "For instance, children who identify with a racial minority that is stereotyped as not doing well in school tend to not do well in school once they learn about the stereotype associated with their race."
}
```

```json
{
  "text": "Tað er samantrýstur kavi við djúpum sprekkum, ið eru fyltar og markeraðar við fløggum. Tað einasta, ið kann ferðast á tí eru sergjørdir traktorar, ið hála sletur við brennievni og útgerð.",
  "target_text": "It's compacted snow with crevasses filled in and marked by flags. It can only be traveled by specialized tractors, hauling sleds with fuel and supplies."
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  Niðanfyri eru føroyskir tekstir við tilhoyrandi týðingum til English.
  ```

- Base prompt template:

  ```text
  Føroyskur tekstur: {text}
  Týðing til English: {target_text}
  ```

- Instruction-tuned prompt template:

  ```text
  Føroyskur tekstur: {text}

  Týð tekstin her omanfyri til English.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset flores-fo-en
```

## Tool calling

### MultiBFCL-fo

MultiBFCL is a machine-translated version of the Berkeley Function Calling Leaderboard
(BFCL-v2), created by Dan Saattrup Smart at [syv.ai](https://syv.ai/) and published as
[syvai/multi-bfcl](https://huggingface.co/datasets/syvai/multi-bfcl). The source is
based on the [Berkeley Function Calling Leaderboard
v2](https://openreview.net/forum?id=2GmDdhBdDk); translations were generated with
GPT-6-sol. The examples shown here use English function names and descriptions; user
questions are translated (the Portuguese subset uses the upstream `pt-pt` variant).

The source test split has 2,501 examples in ten categories:

- `live_multiple` (1,053)
- `live_parallel_multiple` (24)
- `live_parallel` (16)
- `live_simple` (258)
- `multiple` (200)
- `parallel_multiple` (200)
- `parallel` (200)
- `simple_java` (100)
- `simple_javascript` (50)
- `simple_python` (400)

The converter shuffles the 2,501 source test rows with seed 42, assigns the first 2,048
rows to test, the next 256 to validation, and leaves the remaining 197 unused. The
published EuroEval dataset therefore contains 256 validation and 2,048 test examples,
with no training split. EuroEval evaluates this task zero-shot on validation by
default. Translation quality may vary and affect results.

Here are two examples from the published validation split. The `text` value is shown
verbatim and contains both the serialized function definitions and translated user
question. `target_text` is stored as a JSON string; it is decoded below for readability.
Both displayed fields are complete (not abbreviated):

```json
{
  "text": "Functions:\n[{\"name\": \"melody_generator\", \"description\": \"Create a melody based on specified notes.\", \"parameters\": {\"type\": \"dict\", \"required\": [\"note_sequence\"], \"properties\": {\"note_sequence\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}, \"description\": \"The sequence of notes for the melody.\"}, \"instrument\": {\"type\": \"string\", \"default\": \"Bass\", \"description\": \"The instrument to play the melody, e.g. Bass.\"}}}}, {\"name\": \"beat_generator\", \"description\": \"Generate a beat based on specified genre and beats per minute.\", \"parameters\": {\"type\": \"dict\", \"required\": [\"genre\", \"bpm\"], \"properties\": {\"genre\": {\"type\": \"string\", \"description\": \"The genre of the beat, e.g. Hip Hop.\"}, \"bpm\": {\"type\": \"integer\", \"description\": \"The beats per minute of the beat.\"}, \"scale\": {\"type\": \"string\", \"description\": \"The scale for the beat, e.g. Major.\", \"default\": \"Major\"}}}}]\nQuestion: Ger ein hiphop-rytm úr 95 sløgum um minuttin í durtónastiga og ger eina bassmelodi við tónunum C4, E4, F4 og G4.",
  "target_text": [
    {
      "beat_generator": {
        "genre": [
          "Hip Hop",
          "hip hop"
        ],
        "bpm": [
          95
        ],
        "scale": [
          "Major",
          "major",
          ""
        ]
      }
    },
    {
      "melody_generator": {
        "note_sequence": [
          [
            "C4",
            "E4",
            "F4",
            "G4"
          ]
        ],
        "instrument": [
          "Bass",
          ""
        ]
      }
    }
  ]
}
```

```json
{
  "text": "Functions:\n[{\"name\": \"calc_area_triangle\", \"description\": \"Calculate the area of a triangle with the formula area = 0.5 * base * height.\", \"parameters\": {\"type\": \"dict\", \"required\": [\"base\", \"height\"], \"properties\": {\"base\": {\"type\": \"integer\", \"description\": \"The length of the base of the triangle in meters.\"}, \"height\": {\"type\": \"integer\", \"description\": \"The perpendicular height of the triangle from the base to the opposite vertex in meters.\"}}}}]\nQuestion: Tú ætlar at gera tríggjar tríkantaðar urtagarðar í bakgarðinum hjá tær. Fyrsti urtagarðurin hevur ein grundlinju, sum er 10 metrar, og eina hædd, sum er 5 metrar. Annar urtagarðurin hevur ein grundlinju, sum er 15 metrar, og eina hædd, sum er 7 metrar. Triði urtagarðurin hevur ein grundlinju, sum er 20 metrar, og eina hædd, sum er 10 metrar. Hvussu stórt er samlaða víddin á teimum trimum urtagørðunum?",
  "target_text": [
    {
      "calc_area_triangle": {
        "base": [
          10
        ],
        "height": [
          5
        ]
      }
    },
    {
      "calc_area_triangle": {
        "base": [
          15
        ],
        "height": [
          7
        ]
      }
    },
    {
      "calc_area_triangle": {
        "base": [
          20
        ],
        "height": [
          10
        ]
      }
    }
  ]
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 0
- No prefix prompt or base prompt template: tool calling is evaluated only for
  instruction-tuned/reasoning generative models.
- Instruction prompt (in English for every language; schematic, not literal runtime
  text):

  ```text
  A list of names and descriptions of functions available, and a user question is given
  below:
  {text}
  Answer with a JSON object matching this schematic; the runtime uses a generated schema:
  {"tool_calls": [
    {"function": "<function name>", "arguments": {"<argument name>": "<value>"}}
  ]}
  Use function names from the provided definitions. Each call includes its function and
  arguments. Return calls in the right order and number, using double quotes for all keys
  and strings, and nothing else (no extra explanatory text).
  ```

Tool-calling accuracy requires the correct number and order of calls and the correct
function names. For arguments, the metric checks each reference argument when the
function has no nonempty required-argument list; otherwise, it checks only required
arguments. Any listed possible value is accepted for each checked argument.

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset multi-bfcl-fo
```
