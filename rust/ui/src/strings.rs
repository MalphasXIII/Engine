pub const TITLE: &str = "Kroll Engine";
pub const NEW: &str = "Nouvelle discussion";
pub const SEARCH: &str = "Rechercher";
pub const DEFAULT_CONVERSATION: &str = "Nouvelle conversation";
pub const DELETE_CONFIRM: &str = "Supprimer ?";
pub const YES: &str = "Oui";
pub const NO: &str = "Non";

pub const BACK: &str = "Retour à la discussion";
pub const SETTINGS: &str = "Réglages";
pub const DIAGNOSTIC: &str = "Diagnostic";
pub const METRICS: &str = "Mesures";
pub const CHAT: &str = "Discussion";
pub const LIVE: &str = "Live";
pub const LIVE_HINT: &str = "Moyenne sur 10 s";
pub const TODAY: &str = "Aujourd'hui";
pub const YESTERDAY: &str = "Hier";
pub const EARLIER: &str = "Plus ancien";
pub const MODEL: &str = "Modèle";
/// Name shown, and what the id given by the server contains.
/// Names of the models of an engine that gives only their ids, found by a part of the id.
pub const KNOWN: [(&str, &str); 2] = [("NemoChonk", "nemo"), ("DeepSeek", "deepseek")];
pub const MODELS_PAGE: &str = "Modèles";
pub const MODELS_HELP: &str = "Un seul modèle est en mémoire à la fois. En charger un retire l'autre.";
pub const FOLDER: &str = "Dossier";
pub const FOLDER_OF: &str = "Dossier de";
pub const NO_FOLDER: &str = "non choisi";
pub const FOLDER_SAVED: &str = "Dossier enregistré";
pub const BROWSE: &str = "Parcourir";
pub const READY_TO_LOAD: &str = "pas chargé";
pub const LOAD_THIS: &str = "Charger ce modèle";
pub const LOADED: &str = "chargé";
pub const LOADING_MODEL: &str = "charge…";
pub const LOAD: &str = "charger";
pub const ABSENT: &str = "absent";
pub const MODEL_ABSENT: &str = "Le moteur ne propose plus ce modèle";
pub const MODEL_FAILED: &str = "Le modèle n'a pas pu être changé";

pub const WELCOME: &str = "Que veux-tu demander ?";
pub const WELCOME_HINT: &str = "Tout reste sur ce PC.";
pub const HINT: &str = "Entrée pour envoyer, Maj + Entrée pour aller à la ligne";
pub const HINT_BUSY: &str = "Échap pour arrêter la réponse";
pub const COPY: &str = "Copier";
pub const COPIED: &str = "Copié";
pub const RETRY: &str = "Refaire la réponse";
pub const STOPPED: &str = "Réponse arrêtée";
pub const FAILED: &str = "La réponse a échoué";
pub const THINKING: &str = "Réflexion en cours";
pub const THOUGHT: &str = "Réflexion";
pub const CODE: &str = "code";
pub const NOT_READY: &str = "Le modèle n'est pas encore prêt";

pub const LOAD_NAMED: &str = "Charger";
pub const UNLOAD: &str = "Décharger";
pub const UNLOADING: &str = "Déchargement…";
pub const UNLOADED: &str = "Moteur déchargé";
pub const UNLOAD_CONFIRM: &str = "Le moteur travaille, peut-être pour Hermes. Le décharger coupera la réponse.";
pub const UNLOAD_ANYWAY: &str = "Décharger quand même";
pub const KEEP_LOADED: &str = "Annuler";
pub const STARTING: &str = "Démarrage du moteur…";
pub const START_FAILED: &str = "Le moteur n'a pas démarré. Le détail est dans %LOCALAPPDATA%\\KrollEngine\\serveur.log.";
pub const STOP_FAILED: &str = "Le moteur n'a pas pu être déchargé";
pub const OFFLINE: &str = "Moteur non joignable";
pub const LOADING: &str = "Chargement du modèle";
pub const READY: &str = "Prêt";
pub const READING: &str = "Lit la question";
pub const WRITING: &str = "Écrit";
pub const ENGINE_ERROR: &str = "Erreur du moteur, relance le programme";

pub const MODE: &str = "Mode";
pub const FAST: &str = "Rapide";
pub const EXACT: &str = "Exact";
pub const PERFORMANCE: &str = "Performance";
pub const MODE_HELP: &str = "Rapide saute les experts peu utiles qui ne sont pas en mémoire, avec une petite perte de qualité. Exact et Performance n'en sautent aucun.";
pub const EFFORT: &str = "Réflexion";
pub const EFFORT_HELP: &str = "Le modèle réfléchit avant de répondre. C'est plus long, mais souvent meilleur sur les questions difficiles.";
pub const EFFORT_NAMES: [(u8, &str); 4] = [(0, "Coupée"), (50, "Courte"), (75, "Normale"), (100, "Longue")];
pub const LIMIT: &str = "Longueur maximale";
pub const LIMIT_HELP: &str = "En tokens, réflexion comprise. Un token vaut environ trois quarts de mot.";
pub const NO_LIMIT: &str = "Sans limite";
pub const TEMPERATURE: &str = "Température";
pub const TEMPERATURE_HELP: &str = "À 0, le modèle choisit toujours le mot le plus probable. Plus haut, il varie davantage.";
pub const TOP_P: &str = "Top-p";
pub const TOP_P_HELP: &str = "À moins de 1, les mots les moins probables sont écartés.";
pub const THEME: &str = "Thème";
pub const THEME_NAMES: [(&str, &str); 3] = [("system", "Comme Windows"), ("light", "Clair"), ("dark", "Sombre")];
pub const FONT: &str = "Taille du texte";
pub const SEE_DIAGNOSTIC: &str = "Voir le diagnostic";
pub const COPY_REPORT: &str = "Copier le rapport";
pub const REPORT_HELP: &str = "Le rapport ne contient aucun texte de tes conversations.";
pub const NO_ERROR: &str = "Aucune erreur depuis l'ouverture.";

pub const WRITE: &str = "Écriture";
pub const READ: &str = "Lecture";
pub const CYCLES: &str = "Cycles";
pub const MEMORY: &str = "Mémoire";
pub const LOAD_AND_MEMORY: &str = "Mémoire et activité";
pub const EXPERTS: &str = "Experts";
pub const ACTIVITY: &str = "Activité";
pub const TWO_MINUTES: &str = "2 min";
pub const TEN_SECONDS: &str = "moyenne 10 s";
pub const LAST_SPEED: &str = "tokens/s";
pub const FIRST_WORD: &str = "Premier mot après";
pub const NOW: &str = "Maintenant";
pub const AVERAGE: &str = "Dernière réponse, en moyenne";
pub const LAST_QUESTION: &str = "Dernière question";
pub const CYCLE_TIME: &str = "Durée moyenne";
pub const CYCLE_KEPT: &str = "Tokens gardés par cycle";
pub const DRAFT: &str = "Brouillon accepté";
pub const ONE_CYCLE: &str = "Un cycle";
pub const TWO_SECONDS: &str = "moyenne 2 s";
pub const EXAMPLE: &str = "EXEMPLE, pas une mesure";
pub const NO_TIMELINE: &str = "Ce moteur ne mesure pas le travail et l'attente de chaque partie.";
pub const WORK: &str = "travail";
pub const WAIT: &str = "attente";
pub const LOAD_SHARE: &str = "charge";
pub const COMPUTED: &str = "calculé";
/// Parts of the machine and steps of a cycle, as the engine names them.
pub const TIMELINE: [(&str, &str); 15] = [
    ("cpu", "Xeon"),
    ("gpu", "Carte"),
    ("vram", "Mémoire carte"),
    ("ram", "RAM"),
    ("pcie_down", "PCIe vers la carte"),
    ("pcie_up", "PCIe vers la RAM"),
    ("draft", "Proposition du brouillon"),
    ("prune", "Élagage"),
    ("verify", "Vérification"),
    ("choose", "Choix des experts"),
    ("experts_gpu", "Experts sur la carte"),
    ("experts_cpu", "Experts sur le Xeon"),
    ("copies", "Copies d'experts"),
    ("pick", "Choix des tokens"),
    ("text", "Conversion en texte"),
];
pub const WAITING: &str = "Lecture de la question…";
pub const LOADED_WORD: &str = "Loaded";
pub const EVERYTHING_LOADED: &str = "Tout est chargé";
pub const HIDE_LOADING: &str = "Voir la discussion";
/// What the engine loads, as it names it.
pub const PIECES: [(&str, &str); 9] = [
    ("total", "Modèle entier"),
    ("layer", "Couche"),
    ("embeddings", "Mots d'entrée"),
    ("output", "Matrice de sortie"),
    ("tokenizer", "Tokenizer"),
    ("draft", "Brouillon"),
    ("card", "Copie sur la carte"),
    ("ram", "Experts en RAM"),
    ("warmup", "Préparation carte"),
];
pub const NOTHING_YET: &str = "Rien de mesuré pour l'instant : pose une question.";
pub const PARTS: [&str; 6] = ["cpu", "gpu", "vram", "ram", "pcie_down", "pcie_up"];
pub const NO_CYCLES: &str = "Ce moteur ne mesure pas ses cycles.";
pub const CARD: &str = "Carte graphique";
pub const CPU: &str = "Processeur";
pub const SSD: &str = "Lecture SSD";
pub const CARD_MEMORY: &str = "Mémoire de la carte";
pub const CARD_SHORT: &str = "Carte";
pub const RAM: &str = "RAM";
pub const FOUND: &str = "Trouvés en mémoire";
pub const SKIPPED: &str = "Poids sauté";
pub const ON_CARD: &str = "Sur la carte";
pub const IN_RAM: &str = "En RAM";
pub const CONTEXT: &str = "Place utilisée";
pub const LENGTH: &str = "Longueur";
pub const LIMIT_SHORT: &str = "Limite";
pub const NONE: &str = "–";
/// For a measure that the engine in use does not have.
pub const UNAVAILABLE: &str = "indisponible";
pub const NO_MODELS: &str = "Le moteur ne répond pas : la liste des modèles viendra de lui.";

pub const BAD_ARGUMENT: &str = "Paramètre de ligne de commande invalide";
pub const DATA_PATH: &str = "Dossier de données introuvable";
/// Fields kept from the measures of the engine.
pub const FIELDS: &[&str] = &[
    "state", "mode", "ttft_ms", "prefill_tps", "decode_tps", "average_tps", "vram_used", "vram_total", "ram_used", "ram_total",
    "ssd_read_bytes_per_s", "experts_vram", "experts_ram", "experts_loaded_from_ssd", "cache_hit_rate", "speculative_accept_rate",
    "skipped_weight", "cpu_percent", "gpu_percent", "context_tokens", "context_max",
];
