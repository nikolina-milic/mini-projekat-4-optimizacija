# Mini projekat 4: optimizacija i skaliranje

Projekat demonstrira profilisanje, optimizaciju i skaliranje pipeline-a za obradu
sintetičkih mjerenja temperature, vlažnosti i vazdušnog pritiska. Tri
implementacije daju isti rezultat:

- `process_slow`: referentna Python petlja;
- `process_numpy`: vektorizovana NumPy obrada;
- `process_dask`: blokovska Dask obrada sa thread schedulerom.

## Pokretanje

Potrebni su Python 3.12 ili noviji i Git.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
pytest
python -m scripts.benchmark
```

Brzi primjer obrade 100.000 mjerenja:

```powershell
python -m optimizacija
```

## Profilisanje i usko grlo

Skripta koristi ugrađeni `cProfile` nad 200.000 mjerenja i rezultat čuva u
`results/profile.txt` i `results/profile.prof`. Izvještaj je sortiran po
kumulativnom vremenu. Od ukupno 0,465 s, funkcija `process_slow` je potrošila
0,431 s u sopstvenom tijelu (92,7%). To potvrđuje usko grlo: Python izvršava
tijelo petlje za svaki red, obavlja pojedinačna indeksiranja i računa tri izlazna
niza.

Optimizovana verzija uklanja petlju iz Python nivoa. NumPy iste izraze izvršava
nad cijelim kontinuiranim nizovima u kompajliranom kodu. Dask gradi isti račun kao
graf zadataka, dijeli velike nizove na blokove i izvršava ih preko niti.

## Rezultati

Benchmark je pokrenut 1. decembra 2026. na lokalnoj mašini. Vrijeme je mjereno
sa `time.perf_counter`; za sporu verziju uzet je jedan prolaz, za NumPy najbolji
od tri, a za Dask najbolji od dva prolaza. Prije računanja ubrzanja
`numpy.testing.assert_allclose` potvrđuje isti rezultat sa tolerancijom `1e-12`.

<!-- BENCHMARK_TABLE_START -->
| Broj mjerenja | Python petlja (s) | NumPy (s) | NumPy ubrzanje | Dask (s) | Dask ubrzanje |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25.000 | 0,047212 | 0,000187 | **252,47x** | 0,014155 | 3,34x |
| 100.000 | 0,230159 | 0,002076 | **110,86x** | 0,022526 | **10,22x** |
| 500.000 | 1,181953 | 0,023963 | **49,32x** | 0,047539 | **24,86x** |
| 2.000.000 | 4,687415 | 0,088228 | **53,13x** | 0,136223 | **34,41x** |
<!-- BENCHMARK_TABLE_END -->

![Grafik ubrzanja](results/ubrzanje.png)

Potpuni brojevi dostupni su u `results/benchmark.csv`. Dask na malom skupu ima
trošak pravljenja i raspoređivanja grafa, ali omogućava blokovsku obradu većih
skupova i prelazak na distribuirani scheduler bez promjene formule. Ubrzanje se
ovdje poredi sa početnom Python petljom, jer je ona bazna implementacija zadatka.

## Zaključak

Profilisanje je pokazalo da optimizaciju treba usmjeriti na petlju koja se poziva
za svako mjerenje. Vektorizacija je zadržala isti rezultat i premašila traženo
ubrzanje od 5x. Dask verzija takođe premašuje 5x na većim skupovima, ali za male
ulaze NumPy ostaje bolji izbor zbog manjeg organizacionog troška. Za podatke koji
staju u memoriju jednog računara koristio bih NumPy; za podatke veće od memorije
ili distribuiranu obradu koristio bih Dask sa odgovarajućim brojem radnika i
blokovima prilagođenim raspoloživoj memoriji.

## Upotrijebljeni AI upiti

AI alat (ChatGPT/Codex) korišćen je kao pomoć pri razvoju. Upotrijebljeni su
sljedeći upiti:

1. „Predloži numerički pipeline na kojem se jasno može pokazati razlika između
   obične Python petlje, NumPy vektorizacije i Dask obrade."
2. „Kako da pomoću cProfile prikažem usko grlo i sačuvam čitljiv tekstualni
   izvještaj?"
3. „Napiši test koji provjerava da spora, NumPy i Dask implementacija daju isti
   rezultat uz strogu toleranciju."
4. „Koje informacije treba da sadrži reproduktivan izvještaj o benchmarku?"

AI prijedlozi nisu prihvaćeni bez provjere: testovi potvrđuju ispravnost, a sva
vremena, tabela i grafikon nastaju stvarnim lokalnim mjerenjem.

## Struktura projekta

```text
src/optimizacija/
  __init__.py
  __main__.py
  pipeline.py
scripts/
  benchmark.py
tests/
  test_pipeline.py
results/
  benchmark.csv
  profile.prof
  profile.txt
  ubrzanje.png
pyproject.toml
requirements.txt
requirements-dev.txt
```
