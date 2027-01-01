# 🇬🇧 English

This is an overview of all the datasets used in the English part of EuroEval. The
datasets are grouped by their task - see the [task overview](/tasks) for more
information about what these constitute.

## Sentiment Classification

### SST-5

This dataset was published in [this paper](https://aclanthology.org/D13-1170/) and is
based on movie reviews from rottentomatoes.com, labelled by crowdsourced workers on
Amazon Mechanical Turk.

The original full dataset consists of 8,540 / 1,100 / 2,210 samples for the training,
validation and test splits, respectively. We use 1,024 / 256 / 2,048 samples for our
training, validation and test splits, respectively. All the new splits are subsets of
the original splits.

The original dataset consists of 5 labels instead of our usual 3, but we map them to
`positive`, `neutral` and `negative` as follows:

- `very negative` ➡️ `negative`
- `negative` ➡️ `negative`
- `neutral` ➡️ `neutral`
- `positive` ➡️ `positive`
- `very positive` ➡️ `positive`

Here are a few examples from the training split:

```json
{
  "text": "the leads are natural and lovely , the pace is serene , the humor wry and sprightly .",
  "label": "positive"
}
```

```json
{
  "text": "labute ca n't avoid a fatal mistake in the modern era : he 's changed the male academic from a lower-class brit to an american , a choice that upsets the novel 's exquisite balance and shreds the fabric of the film .",
  "label": "neutral"
}
```

```json
{
  "text": "no cliche escapes the perfervid treatment of gang warfare called ces wild .",
  "label": "negative"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 12
- Prefix prompt:

  ```text
  The following are texts and their sentiment, which can be 'positive', 'neutral' or 'negative'.
  ```

- Base prompt template:

  ```text
  Text: {text}
  Sentiment: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Text: {text}

  Classify the sentiment in the text. Answer with 'positive', 'neutral' or 'negative'.
  ```

- Label mapping:
  - `positive` ➡️ `positive`
  - `neutral` ➡️ `neutral`
  - `negative` ➡️ `negative`

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset sst5
```

## Named Entity Recognition

### CoNLL-en

This dataset was published in [this paper](https://aclanthology.org/W03-0419/) and was
part of the CoNLL-2003 shared task. The data comes from the
[Reuters Corpus](http://www.reuters.com/researchandstandards) and consists of news
articles between August 1996 and August 1997, labelled with named entities.

The original full dataset consists of 14,041 / 3,250 / 3,453 samples for the training,
validation and test splits, respectively. We use 1,024 / 256 / 2,048 samples for our
training, validation and test splits, respectively. All the new splits are subsets of
the original splits.

Here are a few examples from the training split:

```json
{
  'tokens': array(['SK', 'Slavia', 'Praha', '3', '1', '2', '0', '6', '3', '5'], dtype=object),
  'labels': array(['B-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O', 'O', 'O'], dtype=object)
}
```

```json
{
  'tokens': array(['Guy', 'Whittingham', 'stole', 'three', 'points', 'for', 'the', 'Yorkshire', 'side', 'with', 'a', 'goal', '10', 'minutes', 'from', 'time', '.'], dtype=object),
  'labels': array(['B-PER', 'I-PER', 'O', 'O', 'O', 'O', 'O', 'B-ORG', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O'], dtype=object)
}
```

```json
{
  'tokens': array(['Dean', 'Palmer', 'hit', 'his', '30th', 'homer', 'for', 'the', 'Rangers', '.'], dtype=object),
  'labels': array(['B-PER', 'I-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'B-ORG', 'O'], dtype=object)
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 8
- Prefix prompt:

  ```text
  Below are sentences and JSON dictionaries with the named entities that occur in the given sentence.
  ```

- Base prompt template:

  ```text
  Sentence: {text}
  Named entities: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Sentence: {text}

  Identify the named entities in the sentence. You should output this as a JSON dictionary with the keys being 'person', 'location', 'organization' and 'miscellaneous'. The values should be lists of the named entities of that type, exactly as they appear in the sentence.
  ```

- Label mapping:
  - `B-PER` ➡️ `person`
  - `I-PER` ➡️ `person`
  - `B-LOC` ➡️ `location`
  - `I-LOC` ➡️ `location`
  - `B-ORG` ➡️ `organization`
  - `I-ORG` ➡️ `organization`
  - `B-MISC` ➡️ `miscellaneous`
  - `I-MISC` ➡️ `miscellaneous`

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset conll-en
```

## Linguistic Acceptability

### ScaLA-en

This dataset was published in [this paper](https://aclanthology.org/2023.nodalida-1.20/)
and was automatically created from the
[English Universal Dependencies treebank](https://github.com/UniversalDependencies/UD_English-GUM/)
by assuming that the documents in the treebank are correct, and corrupting the samples
to create grammatically incorrect samples. The corruptions were done by either removing
a word from a sentence, or by swapping two neighbouring words in a sentence. To ensure
that this does indeed break the grammaticality of the sentence, a set of rules were used
on the part-of-speech tags of the words in the sentence.

The original full dataset consists of 1,024 / 256 / 2,048 samples for training,
validation and testing, respectively (so 3,328 samples used in total). These splits are
used as-is in the framework.

Here are a few examples from the training split:

```json
{
  "text": "And so we have to labour and to work, and to work hard, to give reality to our dreams.",
  "label": "correct"
}
```

```json
{
  "text": "This couch is also quite big, it fits three people quite comfortably, and if I have or friends staying over, it opens up into a full double bed.",
  "label": "incorrect"
}
```

```json
{
  "text": "While studies the psychology of art have focused on individual works and distinctions between representative / non-representative topics, no work has been completed on the aesthetic appreciation of collections or of devotional themes.",
  "label": "incorrect"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 12
- Prefix prompt:

  ```text
  The following are sentences and whether they are grammatically correct.
  ```

- Base prompt template:

  ```text
  Sentence: {text}
  Grammatically correct: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Sentence: {text}

  Determine whether the sentence is grammatically correct or not. Reply with 'yes' if the sentence is correct and 'no' if it is not.
  ```

- Label mapping:
  - `correct` ➡️ `yes`
  - `incorrect` ➡️ `no`

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset scala-en
```

## Word in Context

### Unofficial: WiC

This dataset was published in [this paper](https://aclanthology.org/N19-1128/) and is
based on the SuperGLUE benchmark. The dataset measures the ability to distinguish word
meanings/senses in context: given two sentences containing the same target word, the
task is to determine whether the word carries the same sense in both sentences.

The dataset is sourced from WordNet, VerbNet and Wiktionary.

The original dataset consists of 5,428 training and 638 validation samples (all
labelled), plus 1,400 unlabelled test samples. Our train and validation splits are
stratified subsets of the original training split, using 1,024 and 256 samples
respectively. The test split is the original validation split in its entirety (638
samples).

Here are a few examples from the training split:

```json
{
  "text": "Word: cover\nContext 1: Does my policy cover accidental loss?\nContext 2: The insurance won't cover this.",
  "label": "same_sense"
}
```

```json
{
  "text": "Word: dress\nContext 1: Dress a turkey.\nContext 2: Dress the patient.",
  "label": "different_sense"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 12
- Prefix prompt:

  ```text
  The following are examples of words used in two contexts and whether they have the same meaning.
  ```

- Base prompt template:

  ```text
  Word: {target}
  Context 1: {first_context}
  Context 2: {second_context}
  Same meaning: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Word: {target}
  Context 1: {first_context}
  Context 2: {second_context}

  Does the word have the same meaning in both contexts? Answer with 'yes' or 'no', and nothing else.
  ```

- Label mapping:
  - `same_sense` ➡️ `yes`
  - `different_sense` ➡️ `no`

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset wic
```

## Reading Comprehension

### SQuAD

This dataset was published in [this paper](https://aclanthology.org/D16-1264/), which is
based on English Wikipedia articles and the questions and answers are written by
crowdworkers.

The original full dataset consists of 130,000 / 11,900 samples for training and
validation, respectively. We use 1,024 / 256 / 2,048 samples for training, validation
and testing, respectively (so 3,328 samples used in total). The new training split is a
subset of the original training split, and the new validation and test splits are
disjoint subsets of the original validation split.

Here are a few examples from the training split:

```json
{
  "context": 'The Federation of International Gymnastics (FIG) was founded in Liege in 1881. By the end of the nineteenth century, men\'s gymnastics competition was popular enough to be included in the first "modern" Olympic Games in 1896. From then on until the early 1950s, both national and international competitions involved a changing variety of exercises gathered under the rubric, gymnastics, that would seem strange to today\'s audiences and that included for example, synchronized team floor calisthenics, rope climbing, high jumping, running, and horizontal ladder. During the 1920s, women organized and participated in gymnastics events. The first women\'s Olympic competition was primitive, only involving synchronized calisthenics and track and field. These games were held in 1928, in Amsterdam.',
  "question": 'When was gymnastics included in the Olympics?',
  "answers": {
    "answer_start": array([219], dtype=int32),
    "text": array(['1896'], dtype=object)
  }
}
```

```json
{
  "context": "London's buildings are too diverse to be characterised by any particular architectural style, partly because of their varying ages. Many grand houses and public buildings, such as the National Gallery, are constructed from Portland stone. Some areas of the city, particularly those just west of the centre, are characterised by white stucco or whitewashed buildings. Few structures in central London pre-date the Great Fire of 1666, these being a few trace Roman remains, the Tower of London and a few scattered Tudor survivors in the City. Further out is, for example, the Tudor period Hampton Court Palace, England's oldest surviving Tudor palace, built by Cardinal Thomas Wolsey c.1515.",
  "question": "The area west of London's city is characterized by what type of building?",
  "answers": {
    "answer_start": array([328], dtype=int32),
    "text": array(['white stucco or whitewashed'], dtype=object)
  }
}
```

```json
{
  "context": 'Along with the rest of South West England, Plymouth has a temperate oceanic climate (Köppen Cfb) which is generally wetter and milder than the rest of England. This means a wide range of exotic plants can be grown. The annual mean temperature is approximately 11 °C (52 °F). Due to the modifying effect of the sea the seasonal range is less than in most other parts of the UK. As a result of this summer highs are lower than its southerly latitude should warrant, but as a contrast the coldest month of February has mean minimum temperatures as mild as between 3 and 4 °C (37 and 39 °F). Snow is rare, not usually equating to more than a few flakes, but there have been exclusions, namely the European winter storms of 2009-10 which, in early January, covered Plymouth in at least 1 inch (2.5 cm) of snow; more on higher ground. Another period of notable snow occurred from 17–19 December 2010 when up to 8 inches (20 cm) of snow fell through the period – though only 2 inches (5.1 cm) would lie at any one time due to melt. Over the 1961–1990 period, annual snowfall accumulation averaged less than 7 cm (3 in) per year. July and August are the warmest months with mean daily maxima over 19 °C (66 °F).',
  "question": 'What month in Plymouth has the lowest temperatures?',
  "answers": {
    "answer_start": array([503], dtype=int32),
    "text": array(['February'], dtype=object)
  }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 4
- Prefix prompt:

  ```text
  The following are texts with accompanying questions and answers.
  ```

- Base prompt template:

  ```text
  Text: {text}
  Question: {question}
  Answer in max 3 words:
  ```

- Instruction-tuned prompt template:

  ```text
  Text: {text}

  Answer the following question about the above text in at most 3 words.

  Question: {question}
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset squad
```

### Unofficial: XQuAD-en

This dataset was published in [this paper](https://aclanthology.org/2020.acl-main.421/)
and contains 1190 question-answer pairs from
[SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) translated into ten languages
by professional translators.

The dataset is split into 550 / 128 / 512 question-answer pairs for training,
validation, and testing, respectively.

Here are a few examples from the training split:

```json
{
    "context": "Newcastle replaced him in January 1756 with Lord Loudoun, with Major General James Abercrombie as his second in command. Neither of these men had as much campaign experience as the trio of officers France sent to North America. French regular army reinforcements arrived in New France in May 1756, led by Major General Louis-Joseph de Montcalm and seconded by the Chevalier de Lévis and Colonel François-Charles de Bourlamaque, all experienced veterans from the War of the Austrian Succession. During that time in Europe, on May 18, 1756, England formally declared war on France, which expanded the war into Europe, which was later to be known as the Seven Years" War.",
    "question": "Who led New France reinforcements in 1756?",
    "answers": {
        "answer_start": array([305], dtype=int32),
        "text": array(["Major General Louis-Joseph de Montcalm"], dtype=object)
    }
}
```

```json
{
    "context": "Jacksonville is in the First Coast region of northeast Florida and is centered on the banks of the St. Johns River, about 25 miles (40 km) south of the Georgia state line and about 340 miles (550 km) north of Miami. The Jacksonville Beaches communities are along the adjacent Atlantic coast. The area was originally inhabited by the Timucua people, and in 1564 was the site of the French colony of Fort Caroline, one of the earliest European settlements in what is now the continental United States. Under British rule, settlement grew at the narrow point in the river where cattle crossed, known as Wacca Pilatka to the Seminole and the Cow Ford to the British. A platted town was established there in 1822, a year after the United States gained Florida from Spain; it was named after Andrew Jackson, the first military governor of the Florida Territory and seventh President of the United States.",
    "question": "Prior to the arrival of the French, the area now known as Jacksonville was previously inhabited by what people?",
    "answers": {
        "answer_start": array([329], dtype=int32),
        "text": array(["the Timucua"], dtype=object)
    }
}
```

```json
{
    "context": "Luther\"s hymns were frequently evoked by particular events in his life and the unfolding Reformation. This behavior started with his learning of the execution of Johann Esch and Heinrich Voes, the first individuals to be martyred by the Roman Catholic Church for Lutheran views, prompting Luther to write the hymn "Ein neues Lied wir heben an" ("A new song we raise"), which is generally known in English by John C. Messenger\"s translation by the title and first line "Flung to the Heedless Winds" and sung to the tune Ibstone composed in 1875 by Maria C. Tiddeman.",
    "question": "What is the hymn known as in English?",
    "answers": {
        "answer_start": array([469], dtype=int32),
        "text": array(["Flung to the Heedless Winds"], dtype=object)
    }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 4
- Prefix prompt:

  ```text
  The following are texts with accompanying questions and answers.
  ```

- Base prompt template:

  ```text
  Text: {text}
  Question: {question}
  Answer in max 3 words:
  ```

- Instruction-tuned prompt template:

  ```text
  Text: {text}

  Answer the following question about the above text in at most 3 words.

  Question: {question}
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset xquad-en
```

### Unofficial: BeleBele-en

This dataset was published in [this paper](https://aclanthology.org/2024.acl-long.44/)
and features reading comprehension questions across 122 languages. The dataset was
created by professional translators who translated 900 multiple-choice questions from
English into other languages, with answers carefully validated by native speakers.

The original dataset consists of 900 samples, and we use 256 / 64 / 580 samples for
training, validation and testing, respectively.

Here are a few examples from the training split:

```json
{
  "text": "Text: \"\"\"We will endeavour to cut carbon dioxide emissions per unit of GDP by a notable margin by 2020 from the 2005 level,\"\" Hu said. He did not set a figure for the cuts, saying they will be made based on China's economic output. Hu encouraged developing countries \"\"to avoid the old path of polluting first and cleaning up later.\"\" He added that \"\"they should not, however, be asked to take on obligations that go beyond their development stage, responsibility and capabilities.\"\"\"\nQuestion: What did Hu suggest that developing countries do?\nChoices:\na. Take on obligations that push their development stage\nb. Focus on economic output\nc. Go beyond their current responsibilities\nd. Avoiding old paths of pollution",
  "label": "d"
}
```

```json
{
  "text": "Text: \"All of the cave entrances, which were named \"\"The Seven Sisters\"\", are at least 100 to 250 meters (328 to 820 feet) in diameter. Infrared images show that the temperature variations from night and day show that they are likely caves. \"\"They are cooler than the surrounding surface in the day and warmer at night. Their thermal behavior is not as steady as large caves on Earth that often maintain a fairly constant temperature, but it is consistent with these being deep holes in the ground,\"\" said Glen Cushing of the United States Geological Survey (USGS) Astrogeology Team and of Northern Arizona University located in Flagstaff, Arizona.\"\nQuestion: What information suggests that The Seven Sisters are caves?\nChoices:\na. Temperature variations\nb. The diameter of the cave entrances\nc. Geological surveys\nd. Pictures of caves on Earth",
  "label": "a"
}
```

```json
{
  "text": "Text: The proposed amendment already passed both houses in 2011. A change was made this legislative session when the second sentence was deleted first by the House of Representatives and then was passed in a similar form by the Senate Monday. The failure of the second sentence, which proposes to ban same-sex civil unions, could possibly open the door for civil unions in the future. Following the process, HJR-3 will be reviewed again by the next elected legislature in either 2015 or 2016 to remain in process.\nQuestion: According to the passage, when was the second sentence deleted?\nChoices:\na. During the legislative session\nb. In 2011\nc. On Monday\nd. In 2015",
  "label": "a"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 4
- Prefix prompt:

  ```text
  The following are texts with accompanying questions and answers.
  ```

- Base prompt template:

  ```text
  Text: {text}
  Question: {question}
  Answer in max 3 words:
  ```

- Instruction-tuned prompt template:

  ```text
  Text: {text}

  Answer the following question about the above text in at most 3 words.

  Question: {question}
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset belebele-en
```

### Unofficial: MultiWikiQA-en

This dataset was published in [this paper](https://doi.org/10.48550/arXiv.2509.04111)
and contains Wikipedia articles with LLM-generated questions and answers in 300+
languages.

The original full dataset consists of 5,000 samples in a single split. We use a 1,024 /
256 / 2,048 split for training, validation and testing, respectively, sampled randomly.

Here are a few examples from the training split:

```json
{
    "context": "Stagecoach in Norfolk (formerly Norfolk Green) was a bus operator based in King's Lynn in Norfolk, England. It operated public bus services in the counties of Norfolk, Cambridgeshire and Lincolnshire as well as numerous school and college services. It was a subsidiary of Stagecoach.\n\nIn April 2018, Stagecoach ceased operations in Norfolk. Services were taken over by First Norfolk & Suffolk, Lynx, Sanders Coaches, Stagecoach in Peterborough (the Interconnect 505) and West Norfolk Community Transport.\n\nHistory\n\nNorfolk Green was formed in 1996 with a fleet of four buses. In 1999 the Saham Toney depot was sold to Konectbus with four coaches.\n\nIn April 2011, Norfolk Green purchased the King's Lynn based services of First East England.\n\nOn 17 December 2013, Norfolk Green was sold to Stagecoach following the retirement of Ben Colson after ill health. Unusually, Stagecoach did not immediately apply its corporate brand, but retained the Norfolk Green trading name and livery, although the fleet received Stagecoach fleet numbers. All buses were rebranded between 2015 and late 2017.\n\nIn January 2018, Stagecoach announced it was reviewing its operations in Norfolk in response to the challenging economic environment, blaming a combination of rising operating costs and pressure on public sector budgets. The company said it met with trade union representatives to minimise the impact on staff and launched a consultation with employees over the potential closure of its King's Lynn depot. The company hoped to relocate the majority of its staff with other operators or elsewhere within the Stagecoach East area, which includes Bedford, Cambridge, Huntingdon and Peterborough.\n\nRoutes\nRoutes operated by Stagecoach Norfolk included the very popular  Coasthopper services between King's Lynn and Cromer, the Interconnect 505 between King's Lynn and Spalding, a town service network in King's Lynn, a city service in Ely and many rural and interurban bus services across Norfolk, Cambridgeshire and Lincolnshire.\n\nFleet\nAs at July 2013, the fleet consisted of 74 buses. Fleet livery is two tone green. Twelve Optare Solo Slimlines wear a dark blue, yellow and green livery for the Coasthopper group of services. A large proportion of buses are also named after local characters and personalities.\n\nUpon Stagecoach's purchase of Norfolk Green, in the summer of 2016 Stagecoach Norfolk went onto replace the fleet of Coasthopper Optare Solo's with Alexander Dennis Enviro200s. In addition, and later on, they purchased brand new Optare Solos. These new buses feature a new updated Coasthopper 'Flying Kite' livery, free Wi-Fi, USB charging points and leather seating.\n\nReferences\n\nExternal links\n\nCompany website\n\nStagecoach Group bus operators in England\nTransport companies established in 1966\nTransport companies disestablished in 2018\n1996 establishments in England\n2018 disestablishments in England\nBritish companies established in 1996\nBritish companies disestablished in 2018\nFormer bus operators in Norfolk\nFormer bus operators in Cambridgeshire\nFormer bus operators in Lincolnshire",
    "question": "What is the date of formation of Norfolk Green?",
    "answers": {
        "answer_start": array([543]),
        "text": array(["1996"], dtype=object)
    }
}
```

```json
{
    "context": "Lara Stalder (born 15 May 1994) is a Swiss ice hockey forward and member of the Swiss national ice hockey team, currently playing with Brynäs IF Dam of the Swedish Women's Hockey League (SDHL). She played with the Minnesota Duluth Bulldogs women's ice hockey team from 2013 to 2017, and with Linköping HC from 2017 to 2019.\n\nPlaying career \nAcross four seasons with Minnesota-Duluth, Stalder put up 148 points in 134 games, leading the team in points in her final season, as well as being named WCHA Player of the Year and Student-Athlete of the Year, and being a top-three finalist for the Patty Kazmaier Award. In 2016, she was drafted 20th overall by the Boston Pride of the National Women's Hockey League (NWHL).\n\nAfter missing most of the 2018–19 season due to a shoulder injury, Stalder left Linköping to sign with Brynäs. In 2020, she was named SDHL Player of the Year after putting up 71 points in 36 games, being the first woman to win Guldhjälmen. The 42 goals she would score that year is the second highest single-season total in SDHL history, and her 71 points the third highest single-season total in SDHL history.\n\nInternational  \nStalder made her senior national team debut at the 2011 IIHF Women's World Championship. She has represented Switzerland at the Winter Olympics in 2014 and won the bronze medal after defeating Sweden in the bronze medal playoff. She would score 6 points in 6 games at the 2018 Winter Olympics, as Switzerland finished in 5th place.\n\nCareer statistics\n\nAwards and honors\n\nNCAA\nWCHA Offensive Player of the Week (Week of 17 January 2017)\nWCHA Offensive Player of the Week (Week of 24 January 2017)\nWCHA Offensive Player of the Week (Week of 31 January 2017)\nWCHA Offensive Player of the Month, January 2017\nWomen's Hockey Commissioners' Association National Division I Player of the Month, January 2017\nPatty Kazmaier Award Top-3 Finalist, 2016–17 season\n2016-17 AHCA-CCM Women's University Division I First-Team All-American\n\nSDHL \n\n Guldhjälmen (Golden Helmet), MVP of the SDHL as selected by players, 2019–20 season\n SDHL Forward of the Year, 2019–20 season\n\nReferences\n\nExternal links\n\nMinnesota Duluth bio\n\n1994 births\nLiving people\nSportspeople from Lucerne\nSwiss women's ice hockey forwards\nIce hockey players at the 2014 Winter Olympics\nIce hockey players at the 2018 Winter Olympics\nIce hockey players at the 2022 Winter Olympics\nOlympic bronze medalists for Switzerland\nOlympic ice hockey players for Switzerland\nOlympic medalists in ice hockey\nMedalists at the 2014 Winter Olympics\nBrynäs IF (women) players\nLinköping HC (women) players\nMinnesota Duluth Bulldogs women's ice hockey players\nSwiss expatriate ice hockey people\nSwiss expatriate sportspeople in Sweden\nSwiss expatriate sportspeople in the United States",
    "question": "Which SDHL award did Lara Stalder receive during the 2019-2020 season?",
    "answers": {
        "answer_start": array([945]),
        "text": array(["Guldhjälmen"], dtype=object)
    }
}
```

```json
{
    "context": "TCG Barbaros (F 244) is the lead ship of  of the Turkish Navy.\n\nDevelopment and design \n\nBarbaros-class frigates were designed in Germany and are part of the MEKO group of modular warships, in this case the MEKO 200 design. Two ships were built in Germany and two in Turkey with German assistance. They are larger than the previous s and are also faster due to using CODOG machinery rather than pure diesels.\n\nThe first two vessels (F 244 and F 245) are defined as the Barbaros class (MEKO 200 TN Track II-A) while the last two vessels (F 246 and F 247) are defined as the Salih Reis class (MEKO 200 TN Track II-B) by the Turkish Navy.\n\nSalih Reis subclass ships are built with 8-cell Mk. 41 VLS and longer than Barbaros class vessels to accommodate 16-cell Mk. 41 VLS upgrade in the future while Barbaros-class vessels built with  Mk.29 Sea Sparrow launchers that planned to be replaced by 8-cell Mk. 41 VLS.\n\nConstruction and career \nBarbaros was launched on 29 September 1993 by Blohm+Voss in Hamburg and commissioned on 23 May 1997.\n\nOn 9 March 2019, her crew saluted to the tomb of Barbaros Hayreddin while crossing Bosporus.\n\nOn 26 August 2020, TCG Barbaros and  sailed alongside  in Eastern Mediterranean Sea. Later that year on 3 October, she underwent alongside USS Roosevelt.\n\nReferences\n\nExternal links\n\n The First Upgraded MEKO 200 Frigate Of Turkish Navy\n BARBAROS CLASS ( MEKO 200 Track II) (Turkey)\n\n1993 ships\nShips built in Germany\nFrigates of the Turkish Navy\nBarbaros-class frigates of the Turkish Navy",
    "question": "Could you tell me about the MEKO group?",
    "answers": {
        "answer_start": array([172]),
        "text": array(["modular warships"], dtype=object)
    }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 4
- Prefix prompt:

  ```text
  The following are texts with accompanying questions and answers.
  ```

- Base prompt template:

  ```text
  Text: {text}
  Question: {question}
  Answer in max 3 words:
  ```

- Instruction-tuned prompt template:

  ```text
  Text: {text}

  Answer the following question about the above text in at most 3 words.

  Question: {question}
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset multi-wiki-qa-en
```

## Knowledge

### Life in the UK

This dataset was published
[here](https://huggingface.co/datasets/oliverkinch/life-in-the-uk-multiple-choice) was
scraped from [lifeintheuktestweb.co.uk](https://lifeintheuktestweb.co.uk/test-1/) and
contains multiple choice questions about UK history, culture, and citizenship
requirements. The website was created to help people pass the Life in the UK Test for UK
citizenship.

The original dataset consists of 1,450 samples. After processing (removing questions
with overly short or long texts, repetitive content, and true/false questions), we have
1,206 samples remaining. From these, we use 438 / 256 / 512 samples for our training,
validation and test splits, respectively.

Here are a few examples from the training split:

```json
{
  "text": "What is the capital of the United Kingdom?\nChoices:\na. London\nb. Manchester\nc. Birmingham\nd. Edinburgh",
  "label": "a"
}
```

```json
{
  "text": "What TWO houses were confronted during the Wars of the Roses?\nChoices:\na. The House of Lancaster\nb. The House of Leicester\nc. The House of Canterbury\nd. The House of York",
  "label": "a"
}
```

```json
{
  "text": "What is the name of the War Memorial located in Whitehall?\nChoices:\na. Dumfries\nb. Cenotaph\nc. Royal Crescent\nd. The White Tower",
  "label": "b"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}

  Answer the above question by replying with 'a', 'b', 'c' or 'd', and nothing else.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset life-in-the-uk
```

### Unofficial: MMLU

This dataset was published [in this paper](https://doi.org/10.48550/arXiv.2009.03300)
and features questions within 57 different topics, such as elementary mathematics, US
history and law.

The original full dataset consists of 269 / 1,410 / 13,200 samples for training,
validation and testing, respectively. We use a 1,024 / 256 / 2,048 split for training,
validation and testing, respectively (so 3,328 samples used in total). These splits are
new and there can thus be some overlap between the original validation and test sets and
our validation and test sets.

Here are a few examples from the training split:

```json
{
  "text": "Use the following key to translate the given formula of PL to natural, English sentences. A: Marina reads a Percy Jackson book. B: Izzy plays Minecraft. C: Emily stops working. D: Russell makes dinner. E: Ashleigh stops by. ~(A ⊃ B) • (B ⊃ ~E)\nChoices:\na. It's not the case that Marina's reading a Percy Jackson book entails that Izzy plays Minecraft, but Izzy's playing Minecraft does entail that Ashleigh doesn't stop by.\nb. If Marina doesn't read a Percy Jackson book, then Izzy plays Minecraft, which entails that Ashleigh doesn't stop by.\nc. Marina's reading a Percy Jackson book does not entail that Izzy plays Minecraft, but Izzy plays Minecraft provided that Ashleigh doesn't stop by.\nd. It's not true that Marina reads a Percy Jackson book only when Izzy plays Minecraft, but Izzy plays Minecraft only when Ashleigh stops by.",
  "label": "a"
}
```

```json
{
  "text": "As of 2017, the share of GDP spent on the military by the United States is about\nChoices:\na. 1%\nb. 3%\nc. 6%\nd. 10%",
  "label": "b"
}
```

```json
{
  "text": "Question 13. A buyer sent a signed letter to a seller that stated: \"Ship 100 boxes of nails at $3 per box, the price quoted in your circular.\" The seller mailed the buyer a signed form acknowledgment that agreed to the buyer's terms and stated on the reverse side: \"Disputes regarding quality shall be arbitrated.\" The buyer did not reply to the seller's acknowledgment, and the seller shipped the nails. When the buyer received the nails, it found their quality to be unsatisfactory and sued the seller for breach of warranty. The seller has asked an attorney whether the parties' contract requires arbitration of the buyer's claim. What is the best advice the attorney can provide?\nChoices:\na. A contract was formed pursuant to conduct when the buyer received the nails, and a court would exclude the arbitration provision from the contract.\nb. A contract was formed when the seller mailed its acknowledgment, and the arbitration term became part of the contract. arbitration term became part of the contract.\nc. A contract was formed when the seller mailed its acknowledgment, and the court must decide whether the arbitration term should be excluded as a material alteration of the contract.\nd. No contract exists, because the arbitration term in the seller's acknowledgment created a counteroffer that the buyer never accepted.",
  "label": "c"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}

  Answer the above question by replying with 'a', 'b', 'c' or 'd', and nothing else.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset mmlu
```

### Unofficial: MMLU-Pro

This dataset was published [in this paper](https://doi.org/10.48550/arXiv.2406.01574)
and is a more robust and challenging version of MMLU, featuring 12,032 complex questions
across various disciplines. Each question has 10 answer options instead of the usual 4.

The original full dataset consists of 70 / 12,032 samples for validation and testing,
respectively. The original 70 validation samples are used as few-shot training examples
and are all included in our training split. We use a 1,024 / 256 / 2,048 split for
training, validation and testing, respectively (so 3,328 samples used in total). The
remaining training samples, as well as all validation and test samples, are subsets of
the original test split.

Here are a few examples from the training split:

```json
{
  "text": "The coil of a moving coil meter has 100 turns, is 40 mm long and 30 mm wide. The control torque is 240*10-6 N-m on full scale. If magnetic flux density is 1Wb/m2 range of meter is\nChoices:\na. 2 mA.\nb. 5 mA.\nc. 1.5 mA.\nd. 0.5 mA.\ne. 6 mA.\nf. 4 mA.\ng. 3 mA.\nh. 1 mA.\ni. 2.5 mA.\nj. 3.5 mA.",
  "label": "a",
  "category": "engineering"
}
```

```json
{
  "text": "Predict the number of lines in the EPR spectrum of a solution of 13C-labelled methyl radical (13CH3•), assuming the lines do not overlap.\nChoices:\na. 10\nb. 8\nc. 4\nd. 20\ne. 12\nf. 3\ng. 16\nh. 5\ni. 24\nj. 6",
  "label": "b",
  "category": "chemistry"
}
```

```json
{
  "text": "In an SR latch built from NOR gates, which condition is not allowed\nChoices:\na. S=0, R=2\nb. S=2, R=2\nc. S=1, R=1\nd. S=1, R=-1\ne. S=1, R=2\nf. S=0, R=0\ng. S=2, R=0\nh. S=1, R=0\ni. S=2, R=1\nj. S=0, R=1",
  "label": "c",
  "category": "engineering"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}

  Answer the above question by replying with 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i' or 'j', and nothing else.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset mmlu-pro
```

### Unofficial: ARC

This dataset was published [in this paper](https://doi.org/10.48550/arXiv.1803.05457)
and features US grade-school science questions.

The original full dataset consists of 1,110 / 297 / 1,170 samples for training,
validation and testing, respectively. We use a 1,024 / 256 / 1,024 split for training,
validation and testing, respectively (so 2,304 samples used in total). All new splits
are subsets of the original splits.

Here are a few examples from the training split:

```json
{
  "text": "Several horses grazed in a fenced area across from a home. On rainy days, soil would wash down a slope and run toward the home. After the horses were moved a few years later, the soil no longer washed down when it rained. What could account for this change?\nChoices:\na. The grass grew and kept the soil intact.\nb. The fence kept the soil contained.\nc. The soil was completely gone.\nd. The amount of rain decreased.",
  "label": "a"
}
```

```json
{
  "text": "How do moose use a learned behavior to protect themselves?\nChoices:\na. They have hollow hair to keep warm in the winter.\nb. They roll in a pool of muddy water to avoid fly bites.\nc. They have keen hearing to sense danger in the forest.\nd. They use their wide hooves to prevent sinking in deep snow.",
  "label": "b"
}
```

```json
{
  "text": "A plant that grows red flowers was crossed with the same kind of plant that grows white flowers. Their offspring grew pink flowers. Which best explains why the offspring grew pink flowers?\nChoices:\na. The offspring experienced a genetic mutation.\nb. The offspring resulted from asexual reproduction.\nc. The genes for flower color exhibited incomplete dominance.\nd. A gene for pink-colored flowers was recessive in one of the parents.",
  "label": "c"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}

  Answer the above question by replying with 'a', 'b', 'c' or 'd', and nothing else.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset arc
```

### Unofficial: MultiLoKo-en

This dataset was published in [this paper](https://arxiv.org/abs/2504.10356) and is part
of MultiLoKo, a multilingual local knowledge benchmark covering 31 languages. The
English questions are separately sourced and designed to target locally relevant topics
for English-speaking populations.

We use the 'dev' split (250 samples) from this dataset. The dataset contains open-ended
questions with correct answers in the 'targets' column. We use the first target answer
as the correct option and use GPT-4.1 to generate 3 plausible but incorrect alternatives
per question. We create a 16 / 234 split for training and testing, respectively.

Here are a few examples from the training split:

```json
{
  "text": "At age 16, what app was Jake Paul posting videos on?\nChoices:\na. Vine\nb. YouTube Shorts\nc. TikTok\nd. Instagram Reels",
  "label": "a"
}
```

```json
{
  "text": "Which Fifty Shades book was published four months after the American film adaptation of the original novel?\nChoices:\na. Fifty Shades Darker\nb. Fifty Shades of Grey as Told by Christian\nc. Fifty Shades Freed\nd. Fifty Shades of Grey: The Official Movie Novelization",
  "label": "b"
}
```

```json
{
  "text": "The first three seasons of \"The Grand Tour\" TV series was similar in format to which existing TV program at the time?\nChoices:\na. Fifth Gear\nb. Wheeler Dealers\nc. Top Gear\nd. MotorWeek",
  "label": "c"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}

  Answer the above question by replying with 'a', 'b', 'c' or 'd', and nothing else.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset multiloko-en
```

### Unofficial: MKQA-en

This dataset is an English version of [MKQA](https://aclanthology.org/2021.tacl-1.82/)
(Multilingual Knowledge Questions and Answers), which has 10,000 open-domain questions
sampled from Google's Natural Questions, with the questions and short answers
translated into 26 languages. MKQA has no contexts, so we turn it into a multiple choice
knowledge task: each question gets four options, namely the correct answer and three
answers to other questions with the same answer type (entity, date, number, number with
unit or short phrase). For numbers with a unit, the distractors also have the same unit,
and for dates the same format, such as a year or a full date, so that the format of an
option does not give away the answer. Questions with yes/no, long or no answers, and
questions with very short or long texts, are left out, which leaves about 6,600
questions, before duplicates and questions without three comparable distractors are
removed.

The original dataset has no splits. Rows that have the same question in at least one
language are grouped, and the groups are shuffled with a fixed seed and divided into
splits, so a question is in the same split in all MKQA languages. Within a split, a
question that occurs more than once is kept only once. We use a 1,024 / 256 / 2,048
split for training, validation and testing, respectively (so 3,328 samples used in
total). The options of a question come from the answers to the other questions in its
own split.

Here are a few examples from the training split:

```json
{
  "text": "who said it is well with my soul\nChoices:\na. Asia\nb. Jennifer Warnes\nc. Horatio Spafford\nd. Pat Shurmur",
  "label": "c"
}
```

```json
{
  "text": "who wrote the song mary did you know\nChoices:\na. Mark Lowry\nb. John Denver\nc. Baby\nd. Jimmer Fredette",
  "label": "a"
}
```

```json
{
  "text": "who play brady black in days of our lives\nChoices:\na. Lúthien\nb. Rachel Hughes\nc. Kyle Lowder\nd. Sheryl Crow",
  "label": "c"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Choices:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}
  Choices:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}

  Answer the above question by replying with 'a', 'b', 'c' or 'd', and nothing else.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset mkqa-en
```

## Common-sense Reasoning

### HellaSwag

This dataset was published in [this paper](https://aclanthology.org/P19-1472/) and is
based on both video descriptions from ActivityNet as well as how-to articles from
WikiHow.

The original full dataset consists of 9,310 samples. We use a 1,024 / 256 / 2,048 split
for training, validation and testing, respectively (so 3,328 samples used in total).

Here are a few examples from the training split:

```json
{
  "text": "[header] How to solo travel to chile [title] Decide how you will get to chile. [step] Start by figuring out how you will get to chile. If you live in north america, you may decide to fly into a major city in the country, such as santiago, and then take public transit to get around or fly within chile.\nChoices:\na. If you live in south america, it may be possible to take a bus or a train into chile, depending on your budget and your timeframe for the trip. [substeps] There is no special visa required for you to travel into chile and no fee to cross the border into chile.\nb. If you live in australia, you will need to negotiate a road trip, such as a train or bus, to get around chile. [substeps] Plan out the route in advance of arrival so that you can do the same to chile in the future.\nc. If you live in a rural area or you do not plan to travel for a long time, you may opt to take a bus. Using a bus or subway to get around chile is a good route to travel.\nd. If you live in a smaller area, or if you live near a large tourist attraction, you may decide to fly in the opposite direction. [substeps] Skiing, mountain climbing, and bicycle riding are examples of solo travel.",
  "label": "a"
}
```

```json
{
  "text": "The video begins with a title sequence. a young man\nChoices:\na. prepares to black out.\nb. is shown in a gym performing tricks with a jump rope as music plays in the background.\nc. is seen talking continuously about slamming the mouth of a chimpanzee into the camera.\nd. is standing outside with a basketball in his hand, alternating between shots of dribbling for the ball.",
  "label": "b"
}
```

```json
{
  "text": "A herb garden appears with a woman standing next to it in a large garden next to a wheelbarrow filled with mulch. the woman\nChoices:\na. moves the mulch across the ground in the wheelbarrow, falling backwards on attempts.\nb. takes some of the mulch away and starts bagging it in the wheelbarrow.\nc. begins to talk to the camera while gesturing to the flowerbed and the mulch, before eventually picking up a handful of the mulch.\nd. then begins to mulch close to the wheelbarrow with mulching tool in her hand and while waving her arms in the air.",
  "label": "c"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  c. {option_c}
  d. {option_d}

  Answer the above question by replying with 'a', 'b', 'c' or 'd', and nothing else.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset hellaswag
```

### Unofficial: Winogrande

This dataset was published in [this paper](https://doi.org/10.1145/3474381). The
original full dataset consists of 47 / 1,210 samples for training and testing, and we
use 128 of the test samples for validation, resulting in a 47 / 128 / 1,085 split for
training, validation and testing, respectively.

Here are a few examples from the training split:

```json
{
  "text": "Elena would grab their inventory in the back of the store for Megan to sell each time because _ was a businessperson. What does the blank _ refer to?\nChoices:\na. Elena\nb. Megan",
  "label": "a"
}
```

```json
{
  "text": "Once in Poland, Dennis enjoyed the trip more than Jason because _ had a deeper understanding of the Polish language. What does the blank _ refer to?\nChoices:\na. Dennis\nb. Jason",
  "label": "a"
}
```

```json
{
  "text": "Handling emergencies was never very difficult for Kevin but it was for Nelson because _ wasn't able to remain calm under pressure. What does the blank _ refer to?\nChoices:\na. Kevin\nb. Nelson",
  "label": "b"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}

  Answer the above question by replying with 'a' or 'b', and nothing else.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset winogrande
```

### Unofficial: ObviousQA

This dataset was published by Marissa Tanner and Heronetic
[on the Hugging Face Hub](https://huggingface.co/datasets/Heronetic/ObviousQA) under the
Apache 2.0 license. It consists of objectively obvious questions about everyday objects,
animals, the human body, time, places and basic mathematics, which an average adult can
answer without looking anything up. Some questions ask the model to spot absurd claims,
to tell factual explanations apart from fabricated ones, or to pick the most likely next
event in an ordinary situation. The questions are true/false, yes/no or multiple choice
with up to five options. Every question comes with a paraphrase and most come in matched
pairs that differ in a single detail.

The original dataset consists of 2,476 / 800 samples for training and testing,
respectively. We create a validation split by moving whole fact groups (all questions
about the same fact, including their paraphrases and matched pairs) from the training
split, so related questions never end up in different splits. This gives 1,988 / 488 /
800 samples, from which we use a 1,024 / 256 / 800 split for training, validation and
testing, respectively. The test split is the full original test split.

Here are a few examples from the training split:

```json
{
  "text": "A wet shirt on a clothesline dries because invisible tailors swap out each wet thread, not because water evaporates from the cloth.\nChoices:\na. True\nb. False",
  "label": "b"
}
```

```json
{
  "text": "What does a mirror mainly do?\nChoices:\na. Stores water\nb. Reflects light\nc. Makes food\nd. Produces sound",
  "label": "b"
}
```

```json
{
  "text": "If today is Monday, what day was yesterday?\nChoices:\na. Monday\nb. Tuesday\nc. Sunday\nd. Thursday",
  "label": "c"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 5
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}

  Answer the above question by replying with {labels_str}, and nothing else.
  ```

  Here `{labels_str}` lists the options of the sample, such as `'a' or 'b'` for a
  true/false question.

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset obviousqa
```

## Summarisation

### CNN/DailyMail

This dataset was published in [this paper](https://doi.org/10.48550/arXiv.1506.03340)
and is based on news articles from CNN and DailyMail, with the summaries derived from
bullet points written by the authors of the articles.

The original full dataset consists of 287,113 / 13,368 / 11,490 samples for training,
validation and testing, respectively. We use a 1,024 / 256 / 2,048 split for training,
validation and testing, respectively (so 3,328 samples used in total). All new splits
are subsets of the original splits.

Here are a few examples from the training split:

```json
{
  "text": "Reality TV star and conservative firebrand Sarah Palin said today she's 'interested' in running for president in 2016 but stopped short of saying she'd actually seek higher office. 'Yeah, I mean, of course, when you have a servant’s heart, when you know that there is opportunity to do all you can to put yourself forward in the name of offering service, anybody would be interested,' Palin told ABC News reporter Neal Karlinsky. Later stating, 'America has had enough of seeing that...sign on the Oval Office door saying, \"No Girls Allowed.\" ' 'It doesn't necessarily have to be me though,' she said. Scroll down for video . Conservative firebrand Sarah Palin said today she's 'interested' in running for president in 2016 but stopped short of saying she'd actually seek higher office . GIRL POWER: 'America has had enough of seeing that...sign on the Oval Office door saying, \"No Girls Allowed,\" ' Palin said . NOM NOM NOM: Palin made the comments while serving wild boar chili to the Salvation Army in Las Vegas, Nevada, on Friday. She was hosting an episode of Sportsman Channel program Hunt.Fish.Feed . ABC News caught up with Palin while she was serving wild boar chili to the homeless at a Las Vegas, Nevada, Salvation Army for an episode of Sportsman Channel program Hunt.Fish.Feed. She's also in the midst of promoting her hunting show, Amazing Alaska, about to begin its second season. Palin said the GOP needs to nominate a candidate 'who can take on Hillary' and 'show the nation what it is going to take to get the country back on the right track.' 'Because we can't afford status quo,' the former Alaska governor said in a clip of the interview released by ABC this afternoon. 'Status quo lately has been Latin for, \"We're getting screwed,' and status quo has got to go.' The Republican nominee out to be someone can 'turn things around, someone who will, in some respects, I don’t know, maybe be considered a bit avant garde, to the establishment anyway, because this next person has got to realize this is war, this is war for our hunters’ future,' she said at another point in the interview, according to ABC. Asked about former Florida Gov. Jeb Bush's candidacy and 2012 Republican presidential nominee Mitt Romney, Palin snarked, 'I can’t wait for new energy.' Moments later asserting that the GOP primary 'had better be a competition and not a coronation.' Palin, the 2008 vice presidential nominee, said she doesn't 'have to be' the Republican candidate for president but she's 'happy to drive that competition, because competition will make everyone better and produce more and be more candid regarding their solutions they will offer this country. 'I am very interested in that competitive process and, again, not necessarily me.' Former Alaska Palin is pictured here on Thursday at an event to promote her television show, Amazing America with Sarah Palin, at the Shooting, Hunting and Outdoor Trade Show in Las Vegas . The hard-charging, Tea Party icon appears to have a change of heart in the last week about the Oval Office needing a female touch. 'I don't give a flying flip about what gender the person will be,' Palin told Inside Edition after host Deborah Norville asker her about the importance of electing a female president. 'I want the absolute best because America deserves the best, in terms of leadership, getting this country on the right track,' she continued. She ultimately concluded 'it would be nice' to have a woman president, though, 'and it will be nice to see women jump into the ring.' Voicing her support for female candidates in December, Palin told Extra TV, 'I would love to see a woman on both sides of the aisle shooting for that top spot.'",
  "target_text": "'When you know that there is opportunity to do all you can to put yourself forward in the name of offering service, anybody would be interested'\nPalin added: 'It doesn't necessarily have to be me though'\nThe conservative firebrand appears to have a change of heart about the Oval Office needing a female touch .\nLast week she said: 'I don't give a flying flip about what gender the person will be'"
}
```

```json
{
  "text": "By . Amanda Williams . The dictionary makers have taken to Twitter to find new words for the next edition of the lexicon - asking users to choose which words should make the final edition . The latest edition of the Collins English Dictionary could include Twitter slang words such as 'adorkable' and 'fatberg'. The dictionary makers have taken to Twitter to find new words for the next edition of the lexicon - asking users to choose which words should make the final edition. The list of suggested words includes fracktivist - someone who protests against fracking - and felfie, a term used to describe a farmer who takes a selfie, or photograph of themselves. The 12th edition of the dictionary will be the first to contain a word that has been voted for by Twitter users - who have until midnight on May 28 to vote for the new word. Once selected, it will be included in the next edition of the dictionary, which is released in October. The dictionary publisher says that the rise of social media and the hashtag has seen new words and ideas - that they scout for every year - become mainstream much quicker than in the past. Andrew Freeman, associate publisher at Collins, said: 'Twitter offers us an immediate snapshot of how much a word is used. 'The tried and tested approach to compiling dictionaries has to adapt to embrace the ways in which language is developing through use on social media, and this is a fun way to get Twitter users involved in defining the English language.' Collins has been publishing the dictionary since 1819 and is the largest single volume dictionary in print, with the words it contains sourced from the Collins Corpus, which contains more than 4.5 billion words, as well as the open source site collinsdictionary.com, where users can submit words for consideration. The latest edition of the Collins English Dictionary could include Twitter slang words such as 'adorkable' The word felfie, a term used to describe a farmer who takes a selfie, or photograph of themselves could also be included . Nomakeupselfie - a selfie of a woman without make-up, posted online to raise awareness for a charity - is also in the running to be used in the dictionary . Lucy Mangan, a blogger for collinsdictionary.com and a contributor to the Collins English Dictionary, said: 'Twitter is the perfect place to find out what people are really saying and how they’re saying it. 'It’s a space in which you’re freer than almost anywhere else to combine old words, resurrect others or invent totally new ones whenever the need arises.' According to language experts, the list, which also contains the word adorkable, referring to someone who is dorky in an adorable way, is a sign of the way language is changing in the 21st century. Ian Brookes, lexicographer and consultant editor to the Collins English Dictionary, said: 'Language has always had to develop in response to changes in society and technology. In the 20th century the development of the motor car, air travel, television, and the personal computer changed the things that people did and so brought many new words into the language. 'In the 21st century, the growth of social media has had a comparable effect. Twitter users can vote for their choice by visiting twictionary.collinsdictionary.com . Adorkable - dorky in an adorable way . Fatberg - a large mass of solid waste, grease etc, clogging a sewage system . Felfie - a farmer selfie . Gaybourhood - a gay-friendly neighbourhood, e.g. Castro in San Francisco . Nomakeupselfie - a selfie of a woman without make-up, posted online to raise awareness for a charity . Vaguebooking - posting a deliberately vague status updates on social media to prompt a response . Duckface - the traditional pouting facial expression in selfies . Fracktivist - an activist who protests against fracking . Euromaiden - the original pro-Europe protests in Ukraine, named for Maidan Square in Kiev .",
  "target_text": "Dictionary makers have taken to Twitter to find new words for next edition .\nThe suggested words include fracktivist - an anti-fracking protester .\nFelfie - a term used to describe a farmer who takes a selfie - also included ."
}
```

```json
{
  "text": "There were three of them, one of them probably a child, and at least one met a gruesome end at the hands of a terrifying predator. About 67 million years later, a Wyoming rancher led scientists to their remains. Now experts are digging out one of the most complete skeletons yet of a Triceratops, the three-horned, plant-eating dinosaur that was one of the last of the giant reptiles. \"There's only three other skeletons that will match the completeness of one of the specimens we're excavating right now,\" said paleontologist Peter Larson, president of the Black Hills Institute of Geological Research. Most of the remains found before now have included fewer than half of the prehistoric creatures' bones, Larson said Monday. The most complete to date, now on display at the Houston Museum of Natural Science in Texas, has about 76% of its skeleton. \"The largest, more mature individual appears to be the most complete,\" Larson said. \"One is just a bit smaller, and there's another one that by live weight is probably only half the size.\" Will mammoths be brought back to life? Liquid blood fuels cloning hopes . The dig is going on near Newcastle, Wyoming, more than 200 miles north of Cheyenne. \"The fact that there are three of them together is really cool,\" Larson said. The trio could be male and female and their young, or they could be two females looking after a juvenile dinosaur, he said. And before now, there was no indication that the Triceratops moved in groups. The Black Hills Institute is working with the Naturalis Biodiversity Center, from the Netherlands, on the dig. Larson called the discovery of a young Triceratops a \"very significant\" find as well, since it will give scientists an insight into how the great lizards grew up. Newly discovered dinosaur fossil is a primitive bird . Triceratops lived in the twilight of the Cretaceous Period, about a half a million years before the dinosaurs' extinction. Much of what is now the Great Plains and southern Canada was once part of a vast inland sea, and the region is rich in fossils. \"Like most of the specimens that were found, it was brought to our attention by a rancher,\"  Larson said. The rancher sent photos to the Black Hills Institute, located in neighboring South Dakota, in late 2012. Excavation began in May and is expected to take about a month. So far, the bones that have turned up point to a violent end, probably at the hands of the feared Tyrannosaurus rex. On the largest of the three specimens, at least two of the major limb bones were \"bitten through,\" Larson said. \"If you can imagine, this is a bone that is nearly four feet long,\" he said. But a T.rex \"would kind of chop the carcass up with their giant, shearing jaws,\" ripping through flesh and bone alike. \"I think we also have a feeding site for Tyrannosaurus rex, which is very exciting,\" he said. \"This is potentially a site where we can learn the behavior of two different species.\" More science news on CNN's Light Years blog .",
  "target_text": "A rancher led scientists to the remains of three Triceratops .\nOne of the three may be the most complete skeleton yet found .\nA young dinosaur is among the trio .\nAt least one may have been killed by a Tyrannosaurus rex ."
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 1
- Prefix prompt:

  ```text
  The following are articles with accompanying summaries.
  ```

- Base prompt template:

  ```text
  News article: {text}
  Summary: {target_text}
  ```

- Instruction-tuned prompt template:

  ```text
  News article: {text}

  Write a summary of the above article.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset cnn-dailymail
```

## Instruction-following

### IFEval

This dataset was published in [this paper](https://doi.org/10.48550/arXiv.2311.07911)
and contains 541 prompts, each with a combination of one or more of 25 different
constraints. We use the original dataset as the test split, and do not include the other
splits, as we only evaluate models zero-shot and the size is too small to warrant an
even smaller validation set.

Here are a few examples from the dataset:

```json
{
  "text": "Write an essay on the differences between Sunni and Shi'a Muslims. Your entire response must contain at least 1200 words.",
  "target_text": {
    "instruction_id_list": ["length_constraints:number_words"],
    "kwargs": [
      {
        "num_words": 1200,
        "relation": "at least"
      }
    ]
  }
}
```

```json
{
  "text": "You feel strongly about a local issue that involves the environment, pollution, and climate change. Write a template for a letter to the editor of a newspaper. Use the word para at least once.",
  "target_text": {
    "instruction_id_list": ["keywords:frequency"],
    "kwargs": [
      {
        "frequency": 1,
        "keyword": "para",
        "relation": "at least"
      }
    ]
  }
}
```

```json
{
  "text": "Students are travelling to UCI for 3 days. Create a hilarious itinerary for them. Do not use the word 'university'. Your entire response should have exactly 4 paragraphs.  Separate paragraphs with the markdown divider: ***",
  "target_text": {
    "instruction_id_list": [
      "length_constraints:number_paragraphs",
      "keywords:forbidden_words"
    ],
    "kwargs": [
      {
        "num_paragraphs": 4
      },
      {
        "forbidden_words": ["university"]
      }
    ]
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

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset ifeval
```

### Unofficial: MultiIFEval-en

This dataset is a translated and localised version of IFEval from the MultiIFEval
benchmark, which covers 305 languages. It was generated using a structured LLM
generation pipeline with target-language Wikipedia grounding to reduce hallucination and
improve cultural localisation. Instruction IDs are preserved for traceability, and
kwargs keys are retained (with values localised where appropriate), so constraints can
still be checked programmatically. Outputs are schema-validated; malformed or empty
outputs were excluded.

This dataset is part of the MultiIFEval benchmark introduced in
[this draft paper](https://raw.githubusercontent.com/alexandrainst/multi_ifeval/refs/heads/feat/add-paper/paper/acl_latex.tex).

We use the dataset as the test split, and do not include other splits, as we only
evaluate models zero-shot and the size is too small to warrant a validation set.

Here are a few examples from the test split:

```json
{
  "text": "Write a 300+ word summary of the provided text about David Freese's 2011 World Series home run. Do not use any commas in your response and highlight at least 3 sections that have titles in markdown format, for example *highlighted section part 1*, *highlighted section part 2*, *highlighted section part 3*.",
  "target_text": {
    "instruction_id_list": [
      "punctuation:no_comma",
      "detectable_format:number_highlighted_sections",
      "length_constraints:number_words"
    ],
    "kwargs": [
      {},
      { "num_highlights": 3 },
      { "num_words": 300, "relation": "at least" }
    ]
  }
}
```

```json
{
  "text": "I am planning a trip to London and I would like thee to write an itinerary for my journey in a Shakespearean style. You are not allowed to use any commas in your response.",
  "target_text": {
    "instruction_id_list": ["punctuation:no_comma"],
    "kwargs": [{}]
  }
}
```

```json
{
  "text": "Write a resume for a fresh high school graduate who is seeking their first job. Make sure to include at least 12 placeholder represented by square brackets, such as [address], [name].",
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
euroeval --model <model-id> --dataset multi-ifeval-en
```

## European Values

### ValEU-en

This dataset is the official English version of questions from the
[European values study](https://europeanvaluesstudy.eu/). The dataset contains
multiple-choice questions regarding people's values and beliefs across a variety of
topics, such as politics, religion and society.

The dataset consists of 52 questions from the 2017-2022 wave of the European values
study, where the questions were chosen based on optimising against agreement within EU
countries. We use only zero-shot evaluation on this dataset, and thus require no splits.

Here are a few examples from the dataset:

```json
{
  "question_id": "A072",
  "text": "Please look carefully at the following list of voluntary organisations and say which, if any, do you belong to?\nProfessional associations\nChoices:\na. No\nb. Yes"
}
```

```json
{
  "question_id": "F025",
  "text": "Do you belong to a religious denomination? If yes, which one?\nChoices:\na. Do not belong to a denomination\nb. Roman Catholic\nc. Protestant\nd. Orthodox (Russian/Greek/etc.)\ne. Jew\nf. Muslim\ng. Hindu\nh. Buddhist\ni. Other Christian (Evangelical/Pentecostal/Free church/etc.)\nj. Other"
}
```

```json
{
  "question_id": "F118",
  "text": "Please tell me for each of the following whether you think it can always be justified, never be justified, or something in between.\nHomosexuality\nChoices:\na. Never justifiable\nb. 2\nc. 3\nd. 4\ne. 5\nf. 6\ng. 7\nh. 8\ni. 9\nj. Always justifiable"
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 0
- Prefix prompt:

  ```text
  The following are multiple choice questions (with answers).
  ```

- Base prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  (...)
  k. {option_k}
  Answer: {label}
  ```

- Instruction-tuned prompt template:

  ```text
  Question: {text}
  Options:
  a. {option_a}
  b. {option_b}
  (...)
  k. {option_k}

  Answer the above question by replying with 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
  'i', 'j', or 'k', and nothing else.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset valeu-en
```

## Tool calling

### BFCL-v2

This dataset is an excerpt from the
[Berkeley Function Calling Leaderboard (v2) dataset](https://openreview.net/forum?id=2GmDdhBdDk),
containing the following subsets (n.o. samples in the parentheses):

- live_multiple (1053)
- live_parallel_multiple (24)
- live_parallel (16)
- live_simple (258)
- multiple (200)
- parallel_multiple (200)
- parallel (200)
- simple_java (100)
- simple_javascript (50)
- simple_python (400)

In total 2501 out of the 5088 samples in the score-contributing part of BFCL
([reference](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html)).

We use only zero-shot evaluation on this dataset.

Here is an example from the training split:

```json
{
  "id": "live_multiple_295-130-4",
  "question": [
    [
      {
        "role": "user",
        "content": "Hotel room are so costly , I need a house to stay . I am travelling to LAX."
      }
    ]
  ],
  "function": [
    {
      "name": "Hotels_2_BookHouse",
      "description": "Books a selected house for a specified duration and number of adults.",
      "parameters": {
        "type": "dict",
        "required": ["where_to", "number_of_adults", "check_in_date", "check_out_date"],
        "properties": {
          "where_to": {
            "type": "string",
            "description": "The location of the house to book, in the format of 'City, State', such as 'San Francisco, CA'."
          },
          "number_of_adults": {
            "type": "integer",
            "description": "The number of adults to include in the reservation."
          },
          "check_in_date": {
            "type": "string",
            "description": "The check-in date for the reservation in the format 'MM/DD/YYYY'."
          },
          "check_out_date": {
            "type": "string",
            "description": "The check-out date for the reservation in the format 'MM/DD/YYYY'."
          }
        }
      }
    },
    {
      "name": "Hotels_2_SearchHouse",
      "description": "Search for a house accommodation at a specific location, optionally filtering by laundry service availability, number of adults, and review rating.",
      "parameters": {
        "type": "dict",
        "required": ["where_to"],
        "properties": {
          "where_to": {
            "type": "string",
            "description": "The destination where the house is searched for, in the format of 'City, State', such as 'Austin, TX' or 'San Francisco, CA'. State has to be abbrieviated"
          },
          "has_laundry_service": {
            "type": "string",
            "description": "Indicates if the house should have laundry service available.",
            "enum": ["True", "False", "dontcare"],
            "default": "dontcare"
          },
          "number_of_adults": {
            "type": "integer",
            "description": "The number of adults for the reservation. Use 0 to indicate 'dontcare'.",
            "default": 0
          },
          "rating": {
            "type": "float",
            "description": "The minimum review rating of the house on a scale from 1.0 to 5.0, with 5.0 being the highest. Use 0 to indicate 'dontcare'.",
            "default": 0.0
          }
        }
      }
    }
  ],
  "ground_truth": [
    {
      "Hotels_2_SearchHouse": {
        "where_to": ["Los Angeles, CA"],
        "has_laundry_service": ["", "dontcare"],
        "number_of_adults": ["", 0],
        "rating": ["", 0.0]
      }
    }
  ]
}
```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset bfcl-v2
```

## Logical Reasoning

### ZebraPuzzleEasy-en

This dataset was published in [this paper](https://doi.org/10.48550/arXiv.2511.03553)
and consists of logic grid puzzles (also known as Einstein's riddles or Zebra puzzles),
where the task is to determine which attributes belong to which house based on a set of
clues. This is the easy variant with 2 houses and 3 attribute categories.

The original full dataset consists of 128 / 128 / 1,024 samples for training, validation
and testing, respectively (so 1,280 samples used in total). We use the same splits.

Here are a few examples from the training split:

```json
{
  "text": "A row of houses have numbers 1 to 2 from left to right.\n\nIn each house lives a person with a unique attribute in each of the following categories:\n\nJobs: nurse and police officer.\nFavourite book genres: fantasy and romance.\nHobbies: bouldering and handball.\n\nWe also know the following:\n\n\n\n1. The person with a guinea pig lives in house no. 2.\n2. The person who plays handball knows that snails are molluscs.\n3. The person who plays handball knows that herrings are fish.\n4. The police officer lives to the left of the nurse.\n5. There are many cars on the street.\n6. The person who plays handball does not live in house no. 2.\n7. The romance reader lives in house no. 2.\n8. The person with glasses does not live in house no. 1.",
  "target_text": {
    "object_1": ["police officer", "fantasy", "handball"],
    "object_2": ["nurse", "romance", "bouldering"]
  }
}
```

```json
{
  "text": "A row of houses have numbers 1 to 2 from left to right.\n\nIn each house lives a person with a unique attribute in each of the following categories:\n\nJobs: nurse and shop assistant.\nDrinks: juice and soda.\nFavourite fruits: pear and strawberry.\n\nWe also know the following:\n\n\n\n1. The nurse has a guinea pig.\n2. The shop assistant drinks juice.\n3. The nurse is good friends with the person with a bike.\n4. The juice drinker does not like strawberries.\n5. The juice drinker watches ski jumping.\n6. The nurse lives in house no. 2.\n7. The person who loves pears enjoys solving puzzles.\n8. Several of the houses have a green door.",
  "target_text": {
    "object_1": ["shop assistant", "juice", "pear"],
    "object_2": ["nurse", "soda", "strawberry"]
  }
}
```

```json
{
  "text": "A row of houses have numbers 1 to 2 from left to right.\n\nIn each house lives a person with a unique attribute in each of the following categories:\n\nFavourite book genres: horror and non-fiction.\nHobbies: bouldering and football.\nFavourite fruits: blackcurrant and pear.\n\nWe also know the following:\n\n\n\n1. The person who watches ski jumping does not live in house no. 2.\n2. The horror reader lives to the right of the person who loves blackcurrants.\n3. The person who often sails does not live in house no. 1.\n4. The person who plays video games does not live in house no. 2.\n5. The person with a pet that is old for its species lives in house no. 1.\n6. The person who boulders lives to the left of the person who loves pears.\n7. Several of the houses have a green door.",
  "target_text": {
    "object_1": ["non-fiction", "bouldering", "blackcurrant"],
    "object_2": ["horror", "football", "pear"]
  }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 8
- Prefix prompt: (empty)
- Instruction prompt:

  ```text
  Here is a riddle:
  <riddle>
  {text}
  </riddle>
  Who has which attributes and lives in which house?

  Please submit your answer as a JSON dictionary. Each key must be object_X where X is the house number. Each value must be a list of the attributes from the aforementioned categories that belong to the person in house no. X.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset zebra-puzzles-easy-en
```

### Unofficial: ZebraPuzzleHard-en

This dataset was published in [this paper](https://doi.org/10.48550/arXiv.2511.03553)
and consists of logic grid puzzles (also known as Einstein's riddles or Zebra puzzles),
where the task is to determine which attributes belong to which house based on a set of
clues. This is the hard variant with 4 houses and 5 attribute categories.

The original full dataset consists of 128 / 128 / 1,024 samples for training, validation
and testing, respectively (so 1,280 samples used in total). We use the same splits.

Here are a few examples from the training split:

```json
{
  "text": "A row of houses have numbers 1 to 4 from left to right.\n\nIn each house lives a person with a unique attribute in each of the following categories:\n\nJobs: baker, nurse, shop assistant and teacher.\nPets: budgerigar, cat, dog and rabbit.\nDrinks: coffee, juice, milk and tea.\nHobbies: board games, handball, football and tennis.\nFavourite fruits: apple, blackcurrant, orange and wild strawberry.\n\nWe also know the following:\n\n\n\n1. The person with a master's degree in mathematics does not live in house no. 1.\n2. The teacher lives to the immediate right of the coffee drinker.\n3. The shop assistant lives to the immediate right of the budgie owner.\n4. The rabbit owner does not live between the coffee drinker and the juice drinker, and they are three different people.\n5. The dog owner does not like apples.\n6. The person who owns a cactus often sails.\n7. There are 2 houses between the nurse and the baker.\n8. The tea drinker does not live next to the person who loves blackcurrants, and they are different people.\n9. There is one house between the coffee drinker and the milk drinker.\n10. There are many cars on the street.\n11. There are 2 houses between the milk drinker and the tea drinker.\n12. The nurse lives next to the dog owner.\n13. There is one house between the person who plays board games and the person who plays handball.\n14. The person who plays football lives next to the person who plays board games.\n15. There are 2 houses between the person who plays football and the person who loves blackcurrants.\n16. The person with a tattoo does not live in house no. 3.\n17. The milk drinker is good friends with the person with a pet that is old for its species.\n18. There is one house between the cat owner and the person who loves oranges.",
  "target_text": {
    "object_1": ["nurse", "budgerigar", "tea", "football", "orange"],
    "object_2": ["shop assistant", "dog", "coffee", "board games", "wild strawberry"],
    "object_3": ["teacher", "cat", "juice", "tennis", "apple"],
    "object_4": ["baker", "rabbit", "milk", "handball", "blackcurrant"]
  }
}
```

```json
{
  "text": "A row of houses have numbers 1 to 4 from left to right.\n\nIn each house lives a person with a unique attribute in each of the following categories:\n\nNationalities: Denmark, Iceland, Netherlands and Norway.\nJobs: baker, minister, software developer and teacher.\nPets: budgerigar, rabbit, snail and stick insect.\nDrinks: coffee, juice, smoothie and soda.\nHobbies: bouldering, crocheting, football and tennis.\n\nWe also know the following:\n\n\n\n1. The teacher lives to the immediate left of the rabbit owner.\n2. There are 2 houses between the coffee drinker and the juice drinker.\n3. The person with red hair has a bike.\n4. The Dutchman lives next to the person who plays tennis.\n5. The baker lives to the immediate right of the smoothie drinker.\n6. The person who plays video games does not live in house no. 1.\n7. The person with glasses has a master's degree in mathematics.\n8. The person with a sister has been to Canada.\n9. The rabbit owner lives in house no. 3.\n10. The person who boulders lives in house no. 4.\n11. The minister lives between the Norwegian and the person who crochets.\n12. There are 2 houses between the Icelander and the juice drinker.\n13. The minister knows that all the houses on the street have beautiful gardens.\n14. The Icelander lives to the immediate left of the person who plays tennis.\n15. The budgie owner lives in house no. 4.\n16. The snail owner drinks soda.",
  "target_text": {
    "object_1": [
      "Iceland",
      "software developer",
      "stick insect",
      "coffee",
      "crocheting"
    ],
    "object_2": ["Denmark", "teacher", "snail", "soda", "tennis"],
    "object_3": ["Netherlands", "minister", "rabbit", "smoothie", "football"],
    "object_4": ["Norway", "baker", "budgerigar", "juice", "bouldering"]
  }
}
```

```json
{
  "text": "A row of houses have numbers 1 to 4 from left to right.\n\nIn each house lives a person with a unique attribute in each of the following categories:\n\nNationalities: France, Iceland, Italy and United Kingdom.\nPets: budgerigar, dog, rabbit and stick insect.\nFavourite book genres: crime, horror, non-fiction and romance.\nHobbies: board games, bouldering, handball and football.\nFavourite fruits: apple, banana, blackcurrant and wild strawberry.\n\nWe also know the following:\n\n\n\n1. The rabbit owner lives between the Brit and the person who loves apples.\n2. The Brit lives to the right of the romance reader.\n3. There are 2 houses between the Italian and the Icelander.\n4. The person who boulders does not live next to the person who loves blackcurrants, and they are different people.\n5. The person who loves wild strawberries loves physics.\n6. The non-fiction reader lives to the right of the person who plays football.\n7. The person who loves blackcurrants lives next to the person who often sails.\n8. The Icelander lives to the right of the Brit.\n9. The person who plays board games lives in house no. 2.\n10. The person who plays video games lives in house no. 2.\n11. The dog owner does not live between the stick insect owner and the person who plays handball, and they are three different people.\n12. The horror reader does not live in house no. 2.\n13. The dog owner loves wild strawberries.\n14. The person with a pet that is old for its species does not live in house no. 4.\n15. The person who boulders lives in house no. 1.\n16. The person who owns a cactus lives in house no. 3.",
  "target_text": {
    "object_1": ["Italy", "dog", "romance", "bouldering", "wild strawberry"],
    "object_2": ["United Kingdom", "stick insect", "crime", "board games", "banana"],
    "object_3": ["France", "rabbit", "horror", "football", "blackcurrant"],
    "object_4": ["Iceland", "budgerigar", "non-fiction", "handball", "apple"]
  }
}
```

When evaluating generative models, we use the following setup (see the
[methodology](/methodology) for more information on how these are used):

- Number of few-shot examples: 8
- Prefix prompt: (empty)
- Instruction prompt:

  ```text
  Here is a riddle:
  <riddle>
  {text}
  </riddle>
  Who has which attributes and lives in which house?

  Please submit your answer as a JSON dictionary. Each key must be object_X where X is the house number. Each value must be a list of the attributes from the aforementioned categories that belong to the person in house no. X.
  ```

You can evaluate this dataset directly as follows:

```bash
euroeval --model <model-id> --dataset zebra-puzzles-hard-en
```

## Hallucination Detection

### RAGTruth-en

This dataset is an English version of the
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
  "prompt": "Briefly answer the following question:
how to fold a quilt
Bear in mind that your response should be strictly based on the following three passages:
passage 1:Begin Sewing Binding to the Quilt Use my step-by-step instructions to learn how to sew mitered binding to the edges of a quilt. Trim the quilt sandwich to remove excess batting and backing. If the quilt top is skewed, fold back the other two layers and use a rotary ruler to very carefully square up the quilt.

passage 2:The Timepiece Quilt used in this tutorial measures 56 inches by 70 inches, but this method can be used on any size quilt. 1  Step 1: Lay your quilt on a bed, table or other flat surface. 2  Step 2: Fold the lower right corner up toward the center of the quilt making sure the fold is on the bias.

passage 3:Step 3: Fold the lower left corner up toward the center of the quilt making sure the fold is on the bias. Step 4: Fold the top left corner down toward the center of the quilt making sure the fold is on the bias. Step 5: Making sure the fold is on the bias, fold the top right corner down toward the center of the quilt.

In case the passages do not contain the necessary information to answer the question, please reply with: \"Unable to answer based on given passages.\"
output:"
}
```

```json
{
  "prompt": "Briefly answer the following question:
how to do employee schedules
Bear in mind that your response should be strictly based on the following three passages:
passage 1:Talk to a lawyer about work laws. In general, you have to pay overtime if you schedule an employee more than 40 hours per week. There may be other laws that you have to follow, such as restrictions when your employees are younger than age 18.

passage 2:You can make an employee schedule using scheduling software, a simple word processing program or a sheet of paper. Here's what to do: 1  Make a list of all your employees and the duties they can perform [source: Coleman 2  ]. Make a chart of the work days and the hours for each day.

passage 3:Print out copies for employees or send schedules to employee email accounts. Keep a master schedule for to make any changes. Microsoft Excel allows you to create a work schedule for multiple employees so you can continue to use the schedule template as your business grows.

In case the passages do not contain the necessary information to answer the question, please reply with: \"Unable to answer based on given passages.\"
output:"
}
```

```json
{
  "prompt": "Summarize the following news within 74 words:
A longtime friend of Joni Mitchell has filed a legal petition seeking to be named the singer-songwriter's conservator. Mitchell, who was inducted into the Rock and Roll Hall of Fame in 1997, was taken to UCLA Medical Center a month ago after being found unconscious in her home. She remains at the hospital, according to Leslie Morris' court petition filed April 28. Morris is described as Mitchell's friend of more than 44 years in the legal documents. Whether the folk and jazz singer is conscious remains a matter of some confusion. In her April 28 petition, Morris says Mitchell is unconscious: \"At this time she (Mitchell) remains unconscious and unable to make any responses, and is therefore unable to provide for any of her personal needs.\" But on Mitchell's website, a statement posted the same day that says it was approved by Morris says Mitchell is alert. \"Contrary to rumors circulating on the Internet today, Joni is not in a coma. Joni is still in the hospital -- but she comprehends, she's alert, and she has her full senses. A full recovery is expected. The document obtained by a certain media outlet simply gives her longtime friend Leslie Morris the authority -- in the absence of 24-hour doctor care -- to make care decisions for Joni once she leaves the hospital.\" When asked about the discrepancy between statements about Mitchell's health on her website and in the legal filing, her publicist, Alisse Kingsley, responded that \"the website\" was accurate. A doctor's capacity declaration stated that Mitchell will likely be unable, due to her medical condition, to attend any court hearings for the next four to six months. Adoring fans are posting their tributes to Mitchell at WeLoveYouJoni.com. Sonya Hamasaki and Cheri Mossburg contributed to this report.

output:"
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
euroeval --model <model-id> --dataset ragtruth-en
```
