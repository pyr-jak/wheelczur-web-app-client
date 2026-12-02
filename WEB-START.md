# Wheelczur w przeglądarce

## Uruchomienie

Windows: kliknij dwukrotnie **Start-Wheelczur.bat**.
Możesz też otworzyć terminal w folderze projektu i wpisać:

```bash
python web_app.py
```

Linux: `python3 web_app.py`. Wymagany jest Python 3.10–3.13.

Otworzy się **http://127.0.0.1:8765/**. Jeśli przeglądarka nie otworzyła się sama,
wklej ten adres ręcznie. Zostaw terminal otwarty.

1. Kliknij **Przygotuj / aktualizuj CPU** (albo CUDA dla karty NVIDIA).
   Instalator tworzy osobne środowisko, instaluje pakiety do strony i analizy,
   dopasowuje scikit-learn do dołączonego modelu, a następnie pobiera/sprawdza
   modele trackera. Postęp jest widoczny w logu na stronie.
2. Kliknij **Uruchom aplikację na CPU** lub **Uruchom aplikację na GPU**.
3. Kliknij **Otwórz aplikację**. CPU działa pod http://127.0.0.1:8766/,
   GPU pod http://127.0.0.1:8767/.
4. Wybierz lub przeciągnij nagranie **MP4** i kliknij **Analizuj nagranie**.

Przycisk **Pobierz / sprawdź modele** pobiera lub naprawia YOLOX-Tiny i RTMPose.
Nie zastępuje Twojego wytrenowanego klasyfikatora. Ten jest dołączony jako
**models/model__001/** — nie musisz go pobierać ani trenować ponownie.
Przy kolejnych uruchomieniach możesz od razu kliknąć uruchomienie aplikacji.

Instalacja wymaga internetu. GPU wymaga sterownika NVIDIA; w Windows także
Visual C++ x64 Runtime. Pakiety CUDA mogą zająć kilka GB. CPU nie wymaga karty NVIDIA.

## Wyniki

- Film ze śledzeniem przedniej i tylnej kończyny: podgląd w przeglądarce i pobieranie MP4.
- Osobne wskazania oraz wyniki `zdrowy` / `chory` obu klasyfikatorów.
- Raport HTML, CSV, JSON i wyniki poszczególnych okien ruchu.
- Postęp przesyłania, wykrywania psa, śledzenia i przygotowania filmu.
- Odświeżenie strony zachowuje bieżącą analizę przez identyfikator w adresie.

Limit filmu: **500 MB**. Pipeline wymaga psa widocznego z boku, poruszającego się
w jednym kierunku, i wystarczającej liczby wyraźnych klatek. Błędy jakości filmu
pojawiają się na stronie. Analizy są kolejkowane, po jednej na środowisko,
z maksymalnie czterema przesłanymi zadaniami naraz.

Wyniki są przechowywane lokalnie w `web_data/` i dostępne przez 24 godziny.
Stare pliki są usuwane przy uruchomieniu serwera i dodawaniu kolejnych analiz.
Przesłany film źródłowy jest usuwany po zakończeniu analizy; wynikowy tracking pozostaje.
Pobierz wyniki, które chcesz zachować.

## Nowy model

Wklej cały folder `model__002/` (lub `model_V002/`) do **models/**.
Musi zawierać `front_model.joblib`, `hind_model.joblib` i `metadata.json`.
Najwyższy numer kompletnej wersji jest wybierany przy **każdym nowym przesłaniu**.
Przykładowo 10 wygrywa z 9. Serwer nie wymaga restartu przy zgodnym środowisku.
Niekompletne foldery nie są wybierane.

Model musi być eksportem tego programu. Jeżeli wymaga innej wersji scikit-learn,
przygotuj środowisko ponownie i zrestartuj aplikację. Szczegóły: `models/README.md`.

## Bezpośrednie uruchomienie i opcje

Po przygotowaniu środowiska, zamiast konfiguratora:

```powershell
.\.venv-cpu\Scripts\python.exe web_app.py --serve --device cpu --port 8766
```

Linux:

```bash
./.venv-cpu/bin/python web_app.py --serve --device cpu --port 8766
```

Można podać `--model-root`, `--models-dir` (ONNX), `--data-root`, `--host`, `--port`
i `--device cuda:0`. `--host 0.0.0.0` udostępnia analizę w sieci lokalnej.
Konfigurator instalacji zawsze jest dostępny wyłącznie lokalnie. Jego port można
zmienić: `python web_app.py --port 8865`; automatyczne otwieranie przeglądarki
można wyłączyć przez `--no-browser`.

Serwer analizy używa Waitress, jednego procesu i kolejki w pamięci. Wyniki
zakończonych zadań są odczytywane również po restarcie; przerwane zadania wymagają
ponownego przesłania. Nie uruchamiaj dwóch serwerów na tym samym `--data-root`.
Strona nie ma kont użytkowników i jest przeznaczona do pracy lokalnej. Do publicznego
hostingu potrzebne są HTTPS, kontrola dostępu oraz odpowiednie limity serwera.
