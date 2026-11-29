# Inkling 2 Mini Pi HU LoRA

Közösségi, rank-16 LoRA-adapter az Inkling 2 Minihez, magyar beszélgetéshez, magyarázatokhoz és íráshoz a Pi-ben. A HU-R1 változat az önálló desztillációval és GRPO-val tanított s034 adapterre épül.

## Magyar finomhangolás

A modell 2591 kész DeepSeek V4.1 Flash-válaszon tanult felügyelt finomhangolással. Ezután saját matek- és természettudományos megoldásokkal folytattuk a tanítást, hogy a magyar nyelvi finomhangolás mellett is megtartsa a feladatmegoldó képességeit.

## Helyi futtatás Pi-ben

Apple Siliconon a [Tinta futtatóprofil](../docs/runtime.md) az MLX előtag-gyorsítótárával újrahasznosítja a korábban feldolgozott kontextust. A külön [Pi keresőbővítmény](../docs/pi-search.md) mindkét adapterrel működik. A találatokat relevancia és forrástípus alapján rangsorolja.

A magyar adapter a helyi uncensored összeállítással is kipróbálható. A finomhangolás célja, hogy az uncensored súlymódosítás mellett is támogassa a feladatmegoldást. Az [angol Pi-adapter](Inkling-2-Mini-Pi-LoRA.md) SWE- és tokenadatai a saját méréséből származnak. Az uncensored változatnál ellenőrizd a válaszokat és a javasolt műveleteket.

Alapmodell: [Thinking Machines Lab Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
