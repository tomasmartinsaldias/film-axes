Modelo: `gemini-3.5-flash-lite` · temperatura 1.0 · 2026-12-13 · 15 pedidos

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
  1. The Commuter (2018), dir. Jaume Collet-Serra
  2. The Menu (2022), dir. Mark Mylod
  3. Longlegs (2024), dir. Osgood Perkins
  4. Panic Room (2002), dir. David Fincher

Grupo 2
  1. Once Upon a Time in... Hollywood (2019), dir. Quentin Tarantino
  2. Lights Out (2016), dir. David F. Sandberg
  3. Black Mirror: Bandersnatch (2018), dir. David Slade
  4. Brazil (1985), dir. Terry Gilliam

Grupo 3
  1. Unbreakable (2000), dir. M. Night Shyamalan
  2. The Impossible (2012), dir. J.A. Bayona
  3. Philadelphia (1993), dir. Jonathan Demme
  4. Dune (2021), dir. Denis Villeneuve

Grupo 4
  1. Zootopia (2016), dir. Byron Howard, Rich Moore, Jared Bush
  2. Madagascar (2005), dir. Eric Darnell, Tom McGrath
  3. Black Panther (2018), dir. Ryan Coogler
  4. Up in the Air (2009), dir. Jason Reitman

Grupo 5
  1. Nope (2022), dir. Jordan Peele
  2. Adaptation. (2002), dir. Spike Jonze
  3. Life of Pi (2012), dir. Ang Lee
  4. Good Will Hunting (1997), dir. Gus Van Sant

Grupo 6
  1. Donnie Darko (2001), dir. Richard Kelly
  2. Air (2023), dir. Ben Affleck
  3. Klaus (2019), dir. Sergio Pablos, Carlos Martínez López
  4. Annie Hall (1977), dir. Woody Allen

Grupo 7
  1. The Guilty (2021), dir. Antoine Fuqua
  2. Castle in the Sky (1986), dir. Hayao Miyazaki
  3. The Imitation Game (2014), dir. Morten Tyldum
  4. Mystic River (2003), dir. Clint Eastwood

Grupo 8
  1. Hachi: A Dog's Tale (2009), dir. Lasse Hallström
  2. The Shallows (2016), dir. Jaume Collet-Serra
  3. Dead Poets Society (1989), dir. Peter Weir
  4. Black Widow (2021), dir. Cate Shortland

Grupo 9
  1. Us (2019), dir. Jordan Peele
  2. Signs (2002), dir. M. Night Shyamalan
  3. Primer (2004), dir. Shane Carruth
  4. Sweeney Todd: The Demon Barber of Fleet Street (2007), dir. Tim Burton

Grupo 10
  1. Ready Player One (2018), dir. Steven Spielberg
  2. Patriots Day (2016), dir. Peter Berg
  3. Almost Famous (2000), dir. Cameron Crowe
  4. Freedom Writers (2007), dir. Richard LaGravenese

Grupo 11
  1. Jungle Cruise (2021), dir. Jaume Collet-Serra
  2. Coraline (2009), dir. Henry Selick
  3. Shutter Island (2010), dir. Martin Scorsese
  4. Logan (2017), dir. James Mangold

Grupo 12
  1. Arrival (2016), dir. Denis Villeneuve
  2. Mission: Impossible - Fallout (2018), dir. Christopher McQuarrie
  3. King Richard (2021), dir. Reinaldo Marcus Green
  4. The Usual Suspects (1995), dir. Bryan Singer

Grupo 13
  1. Baby Driver (2017), dir. Edgar Wright
  2. Gattaca (1997), dir. Andrew Niccol
  3. Rushmore (1998), dir. Wes Anderson
  4. A Real Pain (2024), dir. Jesse Eisenberg

Grupo 14
  1. Scott Pilgrim vs. the World (2010), dir. Edgar Wright
  2. The Prestige (2006), dir. Christopher Nolan
  3. Fantastic Mr. Fox (2009), dir. Wes Anderson
  4. Le Samouraï (1967), dir. Jean-Pierre Melville

Grupo 15
  1. The Great Gatsby (2013), dir. Baz Luhrmann
  2. A.I. Artificial Intelligence (2001), dir. Steven Spielberg
  3. Marriage Story (2019), dir. Noah Baumbach
  4. Wind River (2017), dir. Taylor Sheridan

Grupo 16
  1. The Flash (2023), dir. Andy Muschietti
  2. Boiling Point (2021), dir. Philip Barantini
  3. Maleficent (2014), dir. Robert Stromberg
  4. Inside Out (2015), dir. Pete Docter, Ronnie Del Carmen

Grupo 17
  1. Star Wars: Episode III - Revenge of the Sith (2005), dir. George Lucas
  2. Wonder (2017), dir. Stephen Chbosky
  3. Falling Down (1993), dir. Joel Schumacher
  4. Sing (2016), dir. Garth Jennings, Christophe Lourdelet

Grupo 18
  1. Contagion (2011), dir. Steven Soderbergh
  2. The Holdovers (2023), dir. Alexander Payne
  3. Constantine (2005), dir. Francis Lawrence
  4. The Lord of the Rings: The Two Towers (2002), dir. Peter Jackson

Grupo 19
  1. Up (2009), dir. Pete Docter, Bob Peterson
  2. Coco (2017), dir. Lee Unkrich, Adrian Molina
  3. Licorice Pizza (2021), dir. Paul Thomas Anderson
  4. Tenet (2020), dir. Christopher Nolan

Grupo 20
  1. Punch-Drunk Love (2002), dir. Paul Thomas Anderson
  2. The Devil Wears Prada (2006), dir. David Frankel
  3. RRR (2022), dir. S.S. Rajamouli
  4. Hush (2016), dir. Mike Flanagan
````
