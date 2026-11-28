# Inkling 2 Mini Pi HU LoRA

Közösségi Inkling 2 Mini-adapter magyar beszélgetéshez és forrásokra épülő kereséshez a Pi kódoló ügynökben. Kiadási tervezet.

A kiválasztott HU-R1 checkpoint az s034 SWE-adapterre épül. A magyar finomhangolás 2591 DeepSeek-választ és SWE-példákat használt. Ezt matek- és tudományos példákkal végzett finomhangolás követte. A magyar kiadás célja a természetes magyar válasz és a forrásokkal alátámasztott keresés. A kódolási hatékonysági számok az angol Pi-adapter saját méréséből származnak.

A [Tinta profil](../profiles/pi-native/models.json) a meglévő Pi ügynökkel működik. A [keresőbővítmény](../docs/pi-search.md) opcionálisan, külön használható. Az adaptert eredeti Inkling 2 Mini alapra tanítottuk. A helyi uncensored Inkling-változat ugyanezt a magyar adaptert külön tölti be. Az összeállítás teljesítményét külön értékeljük.

**Felelős használat.** Az uncensored változat kevesebb kérést utasíthat vissza. Korlátozd az ügynök jogosultságait, és ellenőrizd a javasolt műveleteket és válaszokat.

Alapmodell: [Thinking Machines Lab Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
