# GitHub Kurulumu

Bu proje yerel Git deposu olarak hazırlandı. Uzak GitHub deposuna gönderme
işlemi kimlik doğrulama ve depo adresi gerektirdiği için yapılmadı.

## Uzak depo ekleme

```bash
git remote add origin https://github.com/KULLANICI/REPO.git
git branch -M main
git push -u origin main
```

## CI

`.github/workflows/tests.yml` her push ve pull request'te Python 3.11 üzerinde
`pytest tests -q` çalıştırır. Testler NumPy ve pytest gerektirir.

## Yerel doğrulama

```bash
python3 -m pytest tests -q
```
