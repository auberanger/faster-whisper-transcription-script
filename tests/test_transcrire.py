import importlib.metadata
import json
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# Assure l'import de transcrire depuis la racine du dépôt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import transcrire  # noqa: E402


def _fake_urlopen(payload):
    body = json.dumps(payload).encode("utf-8")
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class TestVerifierMajFasterWhisper:
    def test_nouvelle_version_disponible_affiche_avertissement(self, capsys):
        with patch("transcrire.importlib.metadata.version", return_value="1.2.1"), patch(
            "transcrire.urllib.request.urlopen",
            return_value=_fake_urlopen({"info": {"version": "1.3.0"}}),
        ):
            resultat = transcrire.verifier_maj_faster_whisper()

        assert resultat == "1.3.0"
        sortie = capsys.readouterr().out
        assert "1.3.0" in sortie
        assert "1.2.1" in sortie
        assert "pip install -U faster-whisper" in sortie

    def test_version_a_jour_aucun_avertissement(self, capsys):
        with patch("transcrire.importlib.metadata.version", return_value="1.10.0"), patch(
            "transcrire.urllib.request.urlopen",
            return_value=_fake_urlopen({"info": {"version": "1.2.1"}}),
        ):
            resultat = transcrire.verifier_maj_faster_whisper()

        assert resultat is None
        assert capsys.readouterr().out == ""

    def test_ignore_prerelease_si_version_installee_stable(self, capsys):
        with patch("transcrire.importlib.metadata.version", return_value="1.2.1"), patch(
            "transcrire.urllib.request.urlopen",
            return_value=_fake_urlopen({"info": {"version": "1.3.0rc1"}}),
        ):
            resultat = transcrire.verifier_maj_faster_whisper()

        assert resultat is None
        assert capsys.readouterr().out == ""

    def test_erreur_reseau_silencieuse(self, capsys):
        with patch("transcrire.importlib.metadata.version", return_value="1.2.1"), patch(
            "transcrire.urllib.request.urlopen",
            side_effect=urllib.error.URLError("offline"),
        ):
            resultat = transcrire.verifier_maj_faster_whisper()

        assert resultat is None
        assert capsys.readouterr().out == ""

    def test_paquet_non_installe_silencieux(self):
        with patch(
            "transcrire.importlib.metadata.version",
            side_effect=importlib.metadata.PackageNotFoundError("faster-whisper"),
        ):
            assert transcrire.verifier_maj_faster_whisper() is None


class TestPreparerModele:
    def test_premier_lancement_telecharge_modele(self, tmp_path):
        cache_dir = tmp_path / "snapshots" / "rev111"
        cache_dir.mkdir(parents=True)
        (cache_dir / "model.bin").write_bytes(b"ok")

        def fake_snapshot(depot, allow_patterns=None, local_files_only=False):
            if local_files_only:
                raise FileNotFoundError("absent")
            return str(cache_dir)

        with patch("transcrire.snapshot_download", side_effect=fake_snapshot) as mock_dl:
            chemin = transcrire.preparer_modele("large-v3-turbo")

        assert chemin == str(cache_dir)
        assert mock_dl.call_count == 2

    def test_telechargement_incomplet_retelecharge_modele(self, tmp_path):
        incomplet_dir = tmp_path / "snapshots" / "rev_part"
        incomplet_dir.mkdir(parents=True)
        complet_dir = tmp_path / "snapshots" / "rev_full"
        complet_dir.mkdir(parents=True)
        (complet_dir / "model.bin").write_bytes(b"ok")

        def fake_snapshot(depot, allow_patterns=None, local_files_only=False):
            return str(incomplet_dir if local_files_only else complet_dir)

        with patch("transcrire.snapshot_download", side_effect=fake_snapshot) as mock_dl:
            chemin = transcrire.preparer_modele("large-v3-turbo")

        assert chemin == str(complet_dir)
        assert mock_dl.call_count == 2

    def test_modele_en_cache_a_jour_ne_retelecharge_pas(self, tmp_path):
        cache_dir = tmp_path / "snapshots" / "abc123"
        cache_dir.mkdir(parents=True)
        (cache_dir / "model.bin").write_bytes(b"ok")

        mock_api = MagicMock()
        mock_api.model_info.return_value = SimpleNamespace(sha="abc123")

        with patch("transcrire.snapshot_download", return_value=str(cache_dir)) as mock_dl, patch(
            "transcrire.HfApi", return_value=mock_api
        ):
            chemin = transcrire.preparer_modele("large-v3-turbo")

        assert chemin == str(cache_dir)
        mock_dl.assert_called_once_with(
            transcrire.DEPOTS_HF["large-v3-turbo"],
            allow_patterns=transcrire.FICHIERS_MODELE,
            local_files_only=True,
        )

    def test_modele_en_cache_obsolete_telecharge_mise_a_jour(self, tmp_path, capsys):
        ancien_dir = tmp_path / "snapshots" / "rev_old"
        ancien_dir.mkdir(parents=True)
        (ancien_dir / "model.bin").write_bytes(b"old")

        nouveau_dir = tmp_path / "snapshots" / "rev_new"
        nouveau_dir.mkdir(parents=True)
        (nouveau_dir / "model.bin").write_bytes(b"new")

        mock_api = MagicMock()
        mock_api.model_info.return_value = SimpleNamespace(sha="rev_new")

        def fake_snapshot(depot, allow_patterns=None, local_files_only=False):
            return str(ancien_dir if local_files_only else nouveau_dir)

        with patch("transcrire.snapshot_download", side_effect=fake_snapshot) as mock_dl, patch(
            "transcrire.HfApi", return_value=mock_api
        ):
            chemin = transcrire.preparer_modele("large-v3-turbo")

        assert chemin == str(nouveau_dir)
        assert mock_dl.call_count == 2
        assert "Mise à jour" in capsys.readouterr().out

    def test_echec_mise_a_jour_repli_sur_cache_local(self, tmp_path, capsys):
        ancien_dir = tmp_path / "snapshots" / "rev_old"
        ancien_dir.mkdir(parents=True)
        (ancien_dir / "model.bin").write_bytes(b"old")

        mock_api = MagicMock()
        mock_api.model_info.return_value = SimpleNamespace(sha="rev_new")

        def fake_snapshot(depot, allow_patterns=None, local_files_only=False):
            if local_files_only:
                return str(ancien_dir)
            raise RuntimeError("erreur réseau")

        with patch("transcrire.snapshot_download", side_effect=fake_snapshot), patch(
            "transcrire.HfApi", return_value=mock_api
        ):
            chemin = transcrire.preparer_modele("large-v3-turbo")

        assert chemin == str(ancien_dir)
        assert "utilisation de la version en cache" in capsys.readouterr().out

    def test_hors_ligne_utilise_cache_local_silencieusement(self, tmp_path, capsys):
        cache_dir = tmp_path / "snapshots" / "rev_old"
        cache_dir.mkdir(parents=True)
        (cache_dir / "model.bin").write_bytes(b"old")

        mock_api = MagicMock()
        mock_api.model_info.side_effect = OSError("offline")

        with patch("transcrire.snapshot_download", return_value=str(cache_dir)), patch(
            "transcrire.HfApi", return_value=mock_api
        ):
            chemin = transcrire.preparer_modele("large-v3-turbo")

        assert chemin == str(cache_dir)
        assert capsys.readouterr().out == ""


class TestMainIntegration:
    def test_main_verifie_mises_a_jour_et_ecrit_sorties(self, tmp_path, monkeypatch):
        audio = tmp_path / "entretien.mp3"
        audio.write_bytes(b"fake audio")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["transcrire.py", str(audio)])

        fake_segment = SimpleNamespace(start=0.0, end=2.0, text=" Bonjour tout le monde. ")
        fake_info = SimpleNamespace(language="fr", language_probability=0.99, duration=2.0)
        fake_model = MagicMock()
        fake_model.transcribe.return_value = ([fake_segment], fake_info)

        with patch("transcrire.verifier_maj_faster_whisper") as mock_fw_check, patch(
            "transcrire.preparer_modele", return_value=str(tmp_path)
        ) as mock_model_prep, patch("transcrire.WhisperModel", return_value=fake_model), patch(
            "transcrire.importlib.util.find_spec", return_value=None
        ):
            transcrire.main()

        mock_fw_check.assert_called_once()
        mock_model_prep.assert_called_once_with("large-v3-turbo")
        assert (tmp_path / "entretien.txt").read_text(encoding="utf-8").strip() == (
            "00:00:00 - 00:00:02: Bonjour tout le monde."
        )
        assert "Bonjour tout le monde." in (tmp_path / "entretien.srt").read_text(encoding="utf-8")


class TestHelpersExistants:
    def test_convertir_et_srt(self):
        assert transcrire.convertir(3661) == "01:01:01"
        assert transcrire.convertir_srt(1.25) == "00:00:01,250"

    def test_lire_et_compter_vocabulaire(self, tmp_path):
        dico = tmp_path / "dico.txt"
        dico.write_text("# commentaire\nESR\nPrécariat\n", encoding="utf-8")
        termes = transcrire.lire_vocabulaire(str(dico))
        assert termes == ["ESR", "Précariat"]
        occ = transcrire.compter_vocabulaire(termes, [{"texte": "L'ESR et le précariat en France."}])
        assert occ == {"ESR": 1, "Précariat": 1}
