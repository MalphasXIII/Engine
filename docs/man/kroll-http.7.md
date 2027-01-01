# kroll-http(7) - interface HTTP de Kroll Engine

## Description

Le serveur de `kroll-engine serve` accepte le format OpenAI. Une réponse est écrite à la fois ; jusqu'à 8 autres demandes attendent leur tour. Si le client se déconnecte, le calcul s'arrête.

## Routes

`POST /v1/chat/completions`
: Réponse à une conversation, entière ou au fil de l'eau avec `"stream": true`.

`GET /v1/models`
: Modèles connus. Les champs `x_...` donnent le moteur, le dossier, la taille et les modes.

`GET /health`
: `200` si le serveur est prêt, `503` pendant un chargement. Ne demande pas de clé.

`GET /metrics`
: Vitesses, mémoire, activité et sondes du moteur. `?timeline=1` demande aussi la mesure des cycles, qui ralentit l'écriture.

`POST /x/models/load`
: `{"model": "ID"}` change de modèle. Répond `202`, puis `/metrics` donne l'avancement.

`POST /x/models/path`
: `{"model": "ID", "path": "DOSSIER"}` change le dossier du modèle pour le prochain chargement.

Par Tailscale, seules les trois premières routes existent.

## Champs d'une demande

`model`, `messages`
: Obligatoires. Texte seulement, pas d'image.

`temperature`, `top_p`
: De 0 à 2 ; de plus de 0 à 1.

`max_tokens` ou `max_completion_tokens`
: Longueur maximale.

`seed`, `stop`
: Graine ; une à quatre suites qui arrêtent la réponse.

`reasoning_effort`
: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, ou un nombre de 1 à 100. Par défaut : 75, comme `high`.

`tools`, `tool_choice`
: Avec NemoChonk seulement. `tool_choice` vaut `auto` ou `none` : rien ne peut forcer un appel.

`x_mode`
: `exact`, `performance` ou `approx`.

`n` différent de 1 et `functions` sont refusés.

## Erreurs

`400`
: Demande invalide, ou champ non pris en charge.

`401`, `403`
: Clé absente ou fausse ; page web ou nom de serveur non autorisé.

`404`
: Route ou modèle inconnu.

`409`
: Changement de modèle impossible pendant une réponse ou un chargement.

`413`, `415`
: Demande trop grande (32 Mio au plus) ; contenu autre que JSON.

`429`
: File d'attente pleine.

`500`, `503`
: Erreur du moteur ; modèle pas encore chargé.

## Exemple

```
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d @demande.json
```

avec, dans `demande.json` :

```
{"model": "ID", "messages": [{"role": "user", "content": "Bonjour"}], "stream": false}
```

## Voir aussi

`kroll-engine`(1), `engine.json`(5)
