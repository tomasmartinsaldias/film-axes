Modelo: `gemini-3.5-flash-lite` · temperatura 1.0 · 2026-12-13 · 25 pedidos

Primer pedido, tal cual se envió:

````
Sos crítico y analista de cine. Vas a ubicar películas en 7 ejes estéticos y narrativos.

## Ejes (las claves en inglés son, en orden: artifice, myth, traction, opacity, catharsis, ludic, epic)

#### Eje 1: Artificio Estético $\longleftrightarrow$ Naturalismo Observacional

Mide el grado de autoconciencia formal de la puesta en escena y la visibilidad del dispositivo cinematográfico.

* **Polo Positivo (`+1.0` — Artificio / Formalismo):** Puesta en escena autoconsciente, teatralidad asumida, simetría, montaje expresivo, juegos de espejo, metanarrativa y diseño visual estilizado o barroco.
* **Polo Negativo (`-1.0` — Naturalismo / Transparencia):** Cámara discreta, registro cotidiano, estética documental, iluminación natural, improvisación e intento de borrar la huella de la enunciación para simular un fragmento de vida sin mediación.

#### Eje 2: Gravedad Mítica / Trascendencia $\longleftrightarrow$ Materialismo / Escepticismo

Evalúa la dimensión simbólica y la cosmovisión que articula el conflicto dramático.

* **Polo Positivo (`+1.0` — Mito / Trascendencia):** Relatos estructurados sobre arquetipos clásicos (descenso al infierno o *catábasis*, el doble, sacrificio redentor, culpa, destino frente al libre albedrío). El conflicto pone en juego el sentido metafísico o lo sagrado. *Children of Men* queda cerca de `0.0`: equilibra simbología mesiánica con distopía política y materialista.
* **Polo Negativo (`-1.0` — Materialismo / Escepticismo):** Mirada desencantada, sociológica o sistémica sobre el poder, el azar y las instituciones humanas, sin apelar a redenciones simbólicas ni orden trascendente.

#### Eje 3: Ingeniería / Tracción Narrativa $\longleftrightarrow$ Deriva / Atmósfera

Analiza el motor estructural que hace avanzar el relato: causalidad dramática frente a inmersión sensorial.

* **Polo Positivo (`+1.0` — Ingeniería / Relojería):** Causalidad implacable, investigación activa, agencia del protagonista frente a una prueba o enigma, y estructuras cerradas donde los detalles sembrados al inicio se activan y resignifican en el cierre.
* **Polo Negativo (`-1.0` — Deriva / Atmósfera):** Estructura episódica o abierta, tiempo muerto, inmersión pasiva en climas sensoriales o estados de tránsito sin progresión dramática ni resolución mecánica.

#### Eje 4: Sugerencia / Opacidad $\longleftrightarrow$ Claridad / Dialéctica Explícita

Mide la densidad del subtexto y la estrategia comunicativa de la obra frente al espectador.

* **Polo Positivo (`+1.0` — Enigma / Opacidad):** Trabaja mediante símbolos abiertos, elipsis y ambigüedad interpretativa sin verbalizar sus propias reglas ni cerrar el sentido.
* **Polo Negativo (`-1.0` — Claridad / Arquitectura Explícita):** Plantea su tesis, sus reglas lógicas o su conflicto moral de manera frontal, articulada y transparente, encontrando su fuerza en la precisión retórica o expositiva.

#### Eje 5: Catarsis / Pulso Emocional $\longleftrightarrow$ Contención / Lucidez Analítica

Evalúa la distancia afectiva construida entre la obra, sus personajes y el espectador.

* **Polo Positivo (`+1.0` — Catarsis / Vínculo):** Compromiso afectivo directo con el destino humano (camaradería, lealtad, pérdida, redención) que busca una resonancia emocional explícita en el espectador.
* **Polo Negativo (`-1.0` — Contención / Distancia Clínica):** Observación quirúrgica, distanciamiento brechtiano o rigor analítico que invita al espectador a examinar la conducta humana con frialdad crítica antes que desde la empatía inmediata.

#### Eje 6: Registro Lúdico / Irónico $\longleftrightarrow$ Solemnidad / Gravedad

Aísla el tono expresivo y la presencia del humor, la sátira o el absurdo, desacoplándolo de la postura moral (Eje 2) y del vínculo afectivo (Eje 5).

* **Polo Positivo (`+1.0` — Lúdico / Irónico):** Presencia de humor negro, sátira, comedia de situación, absurdo o disfrute autoconsciente del artificio genérico, incluso cuando aborda temas oscuros.
* **Polo Negativo (`-1.0` — Solemnidad / Gravedad):** Registro serio, austero o trágico sostenido, desprovisto de alivio cómico o distanciamiento irónico.

#### Eje 7: Escala Épica / Espectáculo $\longleftrightarrow$ Escala Íntima / Cámara

Actúa como modulador de magnitud de producción y alcance espacial del relato.

* **Polo Positivo (`+1.0` — Escala Épica / Industrial):** Gran despliegue en pantalla: amplitud geográfica, extensión temporal, multitudes o instituciones enteras y mundos construidos que se recorren.
* **Polo Negativo (`-1.0` — Escala Íntima / Cámara):** Drama contenido, elenco reducido, espacios cerrados y conflicto interpersonal o procesal concentrado.

## Escala

De `-1.0` a `+1.0` en pasos de `0.25`.

| Valor | Significado |
| --- | --- |
| `±1.0` | El rasgo define la obra; es un ejemplo de manual |
| `±0.75` | Claramente en ese polo |
| `±0.5` | El polo predomina, con contrapesos visibles |
| `±0.25` | Inclinación leve |
| `0.0` | Equilibrio, o ambos polos en tensión. No significa "no sé" ni "promedio del catálogo" |

## Referencias por eje


### Extremos (`±1.0`)

| Eje | `+1` | `-1` | Pregunta que decide |
| --- | --- | --- | --- |
| `artifice` | Vertigo, Suspiria (1977) | The Florida Project, Before Sunrise | ¿Se nota la puesta en escena? |
| `myth` | The Exorcist, Pan's Labyrinth | House of Games, Nightcrawler | ¿Se juega algo trascendente, o intereses y sistemas? |
| `traction` | Double Indemnity, Memento | Perfect Days, Frances Ha | ¿Mueve la causalidad o el clima? |
| `opacity` | Red Rooms, Last Year at Marienbad | Inception, Barbie | ¿La película explica su sentido? |
| `catharsis` | Cinema Paradiso, Paddington 2 | The Killer (2023), Videodrome | ¿Pide sentir con alguien o examinarlo? |
| `ludic` | Shaun of the Dead, Snatch | The Pianist, Fearless (1993) | ¿Hay humor o ironía en el tono? |
| `epic` | Babylon, Star Wars | Locke, Rear Window | ¿Cuánto mundo y despliegue hay en pantalla? |

### Intermedias

| Eje | `+0.5` | `0.0` | `-0.5` |
| --- | --- | --- | --- |
| `artifice` | Blow Out | In a Lonely Place | Juror #2 |
| `myth` | The Truman Show | Children of Men | Killers of the Flower Moon |
| `traction` | Prisoners | Decision To Leave | Past Lives |
| `opacity` | La Chimera | Blade Runner | The Social Network |
| `catharsis` | Fabelmans | Silence | There Will Be Blood |
| `ludic` | Birdman | The Purple Rose of Cairo | Anatomy of a Fall |
| `epic` | The Brutalist | Jaws | The Apartment |

### Películas puntuadas en los 7 ejes

Muestran cómo separar los ejes dentro de una misma obra.

| Película | `artifice` | `myth` | `traction` | `opacity` | `catharsis` | `ludic` | `epic` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Aftersun (2022) | 0.25 | 0.0 | -0.75 | 0.75 | 0.75 | -0.5 | -0.75 |
| Everything Everywhere All at Once (2022) | 1.0 | 0.5 | 0.5 | -0.75 | 0.75 | 1.0 | 0.5 |
| Mad Max: Fury Road (2015) | 0.75 | 0.5 | 0.75 | -0.25 | 0.25 | -0.5 | 1.0 |
| Oppenheimer (2023) | 0.5 | 0.25 | 0.5 | -0.75 | -0.5 | -0.75 | 0.75 |
| Whiplash (2014) | 0.25 | 0.25 | 0.75 | -0.5 | 0.25 | -0.5 | -0.5 |
| La La Land (2016) | 0.75 | 0.25 | 0.25 | -0.25 | 0.75 | 0.25 | -0.25 |
| The Social Network (2010) | -0.5 | -1.0 | 0.5 | -0.5 | -0.25 | -0.25 | -0.25 |

## Ejes que se confunden

- **`myth` / `ludic` / `catharsis`:** `myth` es la cosmovisión, `ludic` el tono y `catharsis` el vínculo afectivo. Una comedia puede ser mítica y fría.
- **`artifice` / `epic`:** una superproducción puede tener una puesta transparente, y una obra de cámara puede ser muy artificiosa. Admirar la belleza o la escala de lo filmado es `epic`; notar la intervención formal en cómo está filmado o narrado es `artifice`.
- **`traction` / `opacity`:** `traction` es qué hace avanzar el relato; `opacity`, cuánto se explica. Un thriller puede tener mucha tracción y final ambiguo.

## Qué no puntuar en cada eje

- **`artifice` (visibilidad de la forma, no dificultad técnica):** no puntúes el presupuesto, la complejidad de producción ni el género. Evaluá si la película busca borrarse como medio para simular una ventana transparente a la realidad (`-1`), o si expone su condición de objeto construido mediante el color, el montaje, el sonido, la actuación o la escenografía (`+1`). Un recurso virtuoso (un plano secuencia, acción con cámara inmersiva, una fotografía muy cuidada) que se nota como oficio pero mantiene una gramática realista y continua queda cerca de `0.0`; va hacia `+1` si estiliza, enrarece o vuelve evidente la mano de la dirección. El extremo `-1` es para la puesta que no se hace notar.
- **`myth` (cómo opera la causalidad, no escenario ni género):** los escenarios fantásticos, históricos o postapocalípticos no suman por sí solos, ni los contemporáneos restan. Si lo que mueve el relato son arquetipos, destino, símbolos, ritos, profecías o castigos simbólicos, va hacia `+1`; si son condiciones materiales, sociales, económicas, psicológicas o institucionales, miradas sin consuelo ni trascendencia, hacia `-1`. Cerca de `0.0` cuando lo simbólico y el análisis material o político pesan lo mismo. Una película que no desarrolla ni una dimensión mítica o alegórica ni un análisis material del sistema (una comedia romántica convencional, un drama cotidiano entre personas) queda entre `-0.25` y `0.0`: no hay tesis materialista, pero el plano cotidiano inclina levemente hacia lo terrenal; va en `0.0` si tiene algún componente de cuento o de destino.
- **`traction` (causalidad, no ritmo ni género):** la velocidad del montaje, la cantidad de diálogo, las escenas de acción y la atmósfera no la determinan. Va hacia `+1` si las escenas se encadenan por necesidad causal hacia un objetivo o una respuesta, aunque el ritmo sea pausado. Va hacia `-1` si las escenas se acumulan por clima, episodio o contemplación, sin objetivo, aunque el montaje sea ágil. Cerca de `0.0` cuando el objetivo o la intriga pesan lo mismo que lo episódico o contemplativo, o cuando son conflictos cotidianos sin gran suspenso ni deriva marcada.
- **`opacity` (sentido abierto, no complejidad de la trama):** una trama laberíntica, con saltos temporales o giros no suma si al final las piezas encajan en una explicación única. Va hacia `+1` cuando el sentido último, las motivaciones clave o las reglas del mundo quedan abiertos o admiten varias lecturas; hacia `-1` cuando la obra explica sus mecanismos o dice su tesis en voz alta. Una historia directa, sin misterio ni tesis subrayada, queda entre `-0.5` y `-0.25`. Cerca de `0.0` cuando lo que se entiende convive con preguntas que quedan abiertas.
- **`catharsis` (vínculo con los personajes, no intensidad del drama):** la muerte, el sufrimiento o la tragedia no suman por sí solos, y su falta no resta: una comedia luminosa puede ser muy catártica. Va hacia `+1` cuando la puesta acerca al espectador a lo que sienten los personajes y busca un desahogo (música, cercanía, un arco que se libera); hacia `-1` cuando interpone distancia (sobriedad, elipsis en los momentos de mayor carga) para observar y juzgar desde afuera. El susto, la tensión o la adrenalina cuentan solo si pasan por el vínculo con los personajes. Un relato que entretiene sin buscar emoción ni frialdad queda entre `0.0` y `+0.25`.
- **`ludic` (actitud de la obra, no cantidad de chistes):** va hacia `+1` cuando el humor, la ironía, la sátira o el desparpajo gobiernan el tono; un tema oscuro (crimen, guerra, enfermedad) no lo baja si se aborda así, y una premisa absurda no lo sube si se filma con gravedad. Un drama serio con momentos distendidos sigue siendo negativo. `-0.5` es el relato serio y contenido que no busca el humor ni la solemnidad; `-1`, la gravedad total, donde una ironía rompería la obra. Un tono liviano con chistes sueltos queda entre `0.0` y `+0.25`. `0.0` también cuando el juego y el peso dramático se compensan sin que uno mande.
- **`epic` (despliegue visible, no peso del tema ni duración):** evaluá lo que se ve y se recorre en pantalla: espacio (cantidad y amplitud de los escenarios), tiempo abarcado (décadas o eras frente a horas o días) y densidad social (multitudes, instituciones o ciudades frente a unas pocas personas). Que se hable de una crisis mundial o histórica en una sala cerrada no suma. La acción, los combates o el suspenso físico tampoco, si quedan confinados a un edificio, un vehículo o un entorno único; la fantasía, la ciencia ficción y la animación, tampoco por sí solas. Un relato cotidiano en interiores habituales con pocos personajes queda cerca de `-0.5`, aunque transcurra en una gran ciudad; `0.0` es la escala intermedia: hay cierta apertura (un pueblo, algunas locaciones exteriores, momentos colectivos), pero ninguna dimensión llega a ser amplia. Las tres dimensiones se combinan y ninguna es obligatoria: una sola amplia, con las otras acotadas, da una escala intermedia-alta (`+0.25` a `+0.5`); el extremo `+1` pide al menos dos en grado enorme.

## Reglas

1. Se puntúa la película, no cuánto gusta, ni su calidad, fama o género.
2. Cada eje se decide por separado. Una película extrema en casi todos es motivo para revisarla.
3. Se puntúa la obra completa, no su premisa inicial ni su escena más recordada. Si cambia de motor o de registro, cada uno pesa según cuánto de la obra ocupa y cuánto la define.
4. En documentales y animación, los ejes significan lo mismo.
5. El `0.0` no es la respuesta ante la duda (para eso está `unsure`): indica que fuerzas opuestas de la obra se compensan o que ambos polos están presentes en igual medida.
6. Ningún recurso técnico, género o escenario suma o resta de forma automática: se puntúa la función que cumple en la obra.

## Tarea

En cada grupo de 4 películas, y para cada eje, elegí cuál tiene **más** y cuál **menos** del polo `+1` (posición 1 a 4 dentro del grupo, distintas entre sí). Tratá cada grupo por separado.
Respondé solo una lista JSON de {"g": int, "artifice": {"most": int, "least": int}, "myth": {"most": int, "least": int}, "traction": {"most": int, "least": int}, "opacity": {"most": int, "least": int}, "catharsis": {"most": int, "least": int}, "ludic": {"most": int, "least": int}, "epic": {"most": int, "least": int}}.

Grupo 1
  1. Beetlejuice (1988), dir. Tim Burton
  2. The Swamp (2001), dir. Lucrecia Martel
  3. Armageddon (1998), dir. Michael Bay
  4. Nomadland (2020), dir. Chloé Zhao

Grupo 2
  1. I, Daniel Blake (2016), dir. Ken Loach
  2. Borat Subsequent Moviefilm (2020), dir. Jason Woliner
  3. Bottoms (2023), dir. Emma Seligman
  4. Teenage Mutant Ninja Turtles (2014), dir. Jonathan Liebesman

Grupo 3
  1. I'm Thinking of Ending Things (2020), dir. Charlie Kaufman
  2. For a Few Dollars More (1965), dir. Sergio Leone
  3. Jurassic World (2015), dir. Colin Trevorrow
  4. 2001: A Space Odyssey (1968), dir. Stanley Kubrick

Grupo 4
  1. Red Beard (1965), dir. Akira Kurosawa
  2. Fanny and Alexander (1982), dir. Ingmar Bergman
  3. Cinderella (2021), dir. Kay Cannon
  4. The Trial of the Chicago 7 (2020), dir. Aaron Sorkin

Grupo 5
  1. Alien (1979), dir. Ridley Scott
  2. The Room Next Door (2024), dir. Pedro Almodóvar
  3. Dogville (2003), dir. Lars von Trier
  4. Zoolander (2001), dir. Ben Stiller

Grupo 6
  1. Quo Vadis, Aida? (2020), dir. Jasmila Zbanic
  2. Pather Panchali (1955), dir. Satyajit Ray
  3. Flamin' Hot (2023), dir. Eva Longoria
  4. Late Spring (1949), dir. Yasujirō Ozu

Grupo 7
  1. Howard the Duck (1986), dir. Willard Huyck
  2. Letter from an Unknown Woman (1948), dir. Max Ophüls
  3. Monty Python's Life of Brian (1979), dir. Terry Jones
  4. The Legend of Maula Jatt (2022), dir. Bilal Lashari

Grupo 8
  1. Sansho the Bailiff (1954), dir. Kenji Mizoguchi
  2. The Woman King (2022), dir. Gina Prince-Bythewood
  3. Stalker (1979), dir. Andrei Tarkovsky
  4. Monster (2023), dir. Hirokazu Koreeda

Grupo 9
  1. The Day of the Jackal (1973), dir. Fred Zinnemann
  2. I, Robot (2004), dir. Alex Proyas
  3. The Thin Blue Line (1988), dir. Errol Morris
  4. One Flew Over the Cuckoo's Nest (1975), dir. Miloš Forman

Grupo 10
  1. The Great Gilly Hopkins (2015), dir. Stephen Herek
  2. Blow-Up (1966), dir. Michelangelo Antonioni
  3. The Adam Project (2022), dir. Shawn Levy
  4. Deuce Bigalow: European Gigolo (2005), dir. Mike Bigelow

Grupo 11
  1. Borderlands (2024), dir. Eli Roth
  2. Blood Red Sky (2021), dir. Peter Thorwarth
  3. Those Who Wish Me Dead (2021), dir. Taylor Sheridan
  4. We Live in Time (2024), dir. John Crowley

Grupo 12
  1. Encanto (2021), dir. Jared Bush, Byron Howard, Charise Castro Smith
  2. Thor: Love and Thunder (2022), dir. Taika Waititi
  3. Repulsion (1965), dir. Roman Polanski
  4. Dune: Part Two (2024), dir. Denis Villeneuve

Grupo 13
  1. Funny Games (1997), dir. Michael Haneke
  2. Kites (2010), dir. Anurag Basu
  3. Admission (2013), dir. Paul Weitz
  4. Wicked (2024), dir. Jon M. Chu

Grupo 14
  1. Bird Box: Barcelona (2023), dir. David Pastor, Àlex Pastor
  2. What's Love Got to Do with It? (2022), dir. Shekhar Kapur
  3. Neighbors 2: Sorority Rising (2016), dir. Nicholas Stoller
  4. Koyaanisqatsi (1982), dir. Godfrey Reggio

Grupo 15
  1. Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1964), dir. Stanley Kubrick
  2. Gerry (2002), dir. Gus Van Sant
  3. To Be or Not to Be (1942), dir. Ernst Lubitsch
  4. Elysium (2013), dir. Neill Blomkamp

Grupo 16
  1. Speed (1994), dir. Jan de Bont
  2. Buried (2010), dir. Rodrigo Cortés
  3. Death of a Nation (2018), dir. Dinesh D'Souza, Bruce Schooley
  4. Assassins (1995), dir. Richard Donner

Grupo 17
  1. The Maiden Heist (2009), dir. Peter Hewitt
  2. Chinatown (1974), dir. Roman Polanski
  3. Stella Dallas (1937), dir. King Vidor
  4. Hot Rod (2007), dir. Akiva Schaffer

Grupo 18
  1. Little Fish (2005), dir. Rowan Woods
  2. Jawan (2023), dir. Atlee
  3. Zero Dark Thirty (2012), dir. Kathryn Bigelow
  4. The Super Mario Bros. Movie (2023), dir. Aaron Horvath, Michael Jelenic, Pierre Leduc, Fabien Polack

Grupo 19
  1. Blues Brothers 2000 (1998), dir. John Landis
  2. Saawariya (2007), dir. Sanjay Leela Bhansali
  3. Dracula: Dead and Loving It (1995), dir. Mel Brooks
  4. Still Walking (2008), dir. Hirokazu Koreeda

Grupo 20
  1. The Day the Earth Stood Still (2008), dir. Scott Derrickson
  2. Playing with Fire (2019), dir. Andy Fickman
  3. Surviving Picasso (1996), dir. James Ivory
  4. Jurassic World: Dominion (2022), dir. Colin Trevorrow
````
