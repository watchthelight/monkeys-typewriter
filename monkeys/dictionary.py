"""Dictionary loading.

Tries the user-supplied path first, then a list of common system paths,
and finally falls back to an embedded curated word list. The fallback is
biased toward short common words because uniform random characters
realistically only stumble on words of 1-5 letters.
"""

from __future__ import annotations

from pathlib import Path

# =====================================================================
# Embedded fallback dictionary (curated, ~3000 words, biased toward
# 1-5 letter common English).
# =====================================================================
_FALLBACK_RAW = """
a i an am as at be by do go he if in is it me my no of on or so to up us we
ad ah am an as at ax be by do eh go ha he hi ho id if in is it me my no of oh
ok on or ow ox pa so to uh um up us we ye yo
the and for are but not you all any can had her was one our out day get has
him his how man new now old see two way who boy did its let put say she too
use act add age ago ask bad bag bat bay bed bet big bit bow box bug bus buy
cab cap car cat cop cow cry cup cut day did dig dip dog dry due ear eat egg
end eye fan far fat few fig fix fly fog fox fun gap gas get got gun gym had
hat hay hen hid hip hit hop hot how hub ice ill ink jar jaw jet job joy jug
key kid kit lab lap law lay leg let lid lie lip log low mad man map mat may
men met mid mix mom mud nap net new now nut oak oar oat odd off oil one our
out owl own pad pal pan pat paw pay pea pen pet pig pin pit pop pot pup put
ram rap rat raw red rib rim rip rob rod row rub rug run sad sat saw say sea
see set sew she shy sin sip sir sit six sky sly son soy spy sun tag tan tap
tar tax tea ten the tie tin tip toe ton too top toy try tub two use van vat
vet vow wag war was wax way web wed wet who why wig win wit yes yet you zip
able acid aged also area army away baby back bake ball band bank base bath
beak beam bean bear beat beef beer bell belt bend best bike bill bind bird
bite blue boat body bold bone book boot born both bowl burn busy cake calm
came camp cane card care case cash cast cell cent chip city clay club coal
coat code cold come cook cool copy corn cost crew crop cube curl dare dark
dash data dawn dead deal dean dear debt deep deer deny desk dial dice dish
dive does done door dose down drag draw drew drop drum dual duck dull dust
duty earn east easy edge edit egos else even ever evil exit eyes face fact
fade fail fair fall farm fast fate fear feed feel feet fell felt file fill
film find fine fire firm fish five flag flat flee flew flip flop flow flux
foam fold folk food fool foot ford fork form fort foul four free from full
fume fund fury fuse gain game gang gate gave gaze gear gene gift girl give
glad goal goes gold golf gone good gown grab gray grew grip grow gulf gust
hair half hall halt hand hang hard harm hate have head hear heat held hell
help here herd hero high hike hill hint hire hive hold hole holy home hope
horn host hour huge hung hunt hurt idea idle inch into iron item jail jazz
join joke jump junk just keen keep kept kick kill kind king kiss knee knew
knot know lack lady lake lamb lamp land lane last late lawn lazy lead leaf
lean leap left lend less life lift like limb line link lion lips list live
load loaf loan lock long look loop lord lose loss lost loud love luck lump
lung made mail main make male mall many mark mask mate math meal mean meat
meet melt menu mere mess mile milk mill mind mine mint mire miss mist mode
mold mole monk mood moon more most move much mute name navy near neat neck
need nest news next nice nine node nope nose note noun null oath odds odor
once only onto open oral oven over pace pack page paid pain pair pale palm
park part pass past path peak pear peer pest pick pier pile pill pine pink
pipe pity plan play plot plug plum plus poem poke pole poll pond pony pool
poor port post pour pray prey prim prop pull pure push quit race rage rail
rain rake rank rare rate read real rear redo reef rely rent rest rice rich
ride ring riot rise risk road roar rock rode role roll roof room root rope
rose ruby rude ruin rule runs rust safe said sail sake sale salt same sand
sane sang sank save scan scar seal seam seat seed seek seem seen self sell
send sent sets sham shed ship shoe shop shot show shut sick side sift sigh
sign silk sing sink site size skin skip slab slam slap slay sled slim slip
slot slow snap snow soak soap sock soft soil sold sole solo some song soon
soot sore sort soul soup sour spam span spar spit spot spun spur stab star
stay stem step stir stop stub such suit sung sunk sure surf swam swap swim
swum tail take tale talk tall tame tang tank tape tart task team tear tell
tend tent term test text than that them then they thin this thus tide tidy
tied tier tile till time tiny tire told tomb tone took tool toot torn toss
tour town toys tray tree trim trip trot true tube tuck tugs tune turf turn
tusk twin type ugly undo unit upon urge used user vain vans vary vase vast
veil vein verb very vest veto vine vise void vote wait wake walk wall ward
warm warn wart wash wave ways weak wear week weep well went were west wets
when whim whip whom wide wife wild will wind wine wing wins wipe wire wise
wish with woke wolf woke woke womb wood wool word wore work worm worn yard
yarn year yell yelp yoga yolk your zero zest zinc zone zoom
about above abuse acres actor adapt admit adopt adult after agent agree
ahead alarm album alert alien alike alive allow alone along alter among
angle angry ankle apart apple apply argue arise armor armed array arrow
aside asked aspen assay aside avoid awake award aware badly baker basis
beach began begin begun being below bench bible bills birth black blade
blame blank blast bleed blend bless blind block blood blown bluff blurb
board boast bones boost booth boots bored borne brain brake brand brass
brave bread break breed brick brief bring broad broke brook broom brush
build built bunch burst cabin cable camel candy carry cause chain chair
chalk champ chant chaos charm chart chase cheap cheat check cheek cheer
chess chest chick chief child chill choir chord chose cigar civic civil
claim clamp clash clasp class claws clean clear cleat clerk click cliff
climb cling clock close cloth cloud clout clown clubs clues coach coast
coats cobra cocoa coins comet comic could count court cover crack craft
cramp crane crash crate crave crawl crazy cream creek creep crepe crest
crews crime crisp crock crops cross crowd crown crude crush crust crypt
curve cycle daily dance dared dates death debit debut decay deeds deers
delay denim depth derby devil diary digit dimly diner dingy dirty ditch
diver dizzy dodge dolls donor doubt dough dover dozen draft drain drama
drank drawn dread dream dress dried drift drink drive drone drown drugs
drums drunk dwarf dwell dying eager eagle early earth easel eased eaten
eaves edges eerie eight elbow elder elect elite elope elude email ember
empty enact ended enemy enjoy enter entry epoch equal error essay event
every exact exalt exist extra fable faces faded faint fairy faith fault
fancy farms favor fears feast fence ferry fetch fever fiber field fiery
fight final finds fines finer fired first fishy fitly fixed flame flash
flask fleck fleet flesh flier flies fling flint flips float flock flood
floor flora flour flown fluid flunk flush flute foamy focus foggy folks
folly fondu force forge forks forms forte forth forty forum found frail
frame frank fraud freed fresh fries frock frogs front frost froth frown
froze fruit fudge fully funds funny fuzzy gable games gangs gauge gauze
gavel geeky genes genie genre ghost ghoul giant gifts gilds given giver
gives glade glaze gleam glide glint gloat globe gloom glory gloss glove
glows gluts gnash gnarl gnats gnome going golds goofy goose grace grade
grain grand grant grape graph grasp grass grave gravy great greed green
greet grief grill grime grind groan groin gross group grout grove growl
grown gruff grunt guard guest guide guild guilt guitars gulps guppy gypsy
habit hacky haiku hairy halts hands handy hangs hardy hares harms harsh
hasty hatch haven havoc hazel heads heaps heard heart heavy hedge hefty
helps hence herbs herds heron hilly hinge hippy hires hitch hives hoard
hoarse hobby hoist holds hooks hoops horse hosed hotel hound house hovel
hover human humid humor hunch hunks hurry husky idiom idiot idler image
imply incur index indie inert infer inlay input inset intro irate ivory
jaded jails jaunt jeans jelly jerks jerky jewel joins joint joker jolly
joust judge juicy jumbo jumps junky kayak kicks kills kinds kings kiosk
kites kitty knack knead kneel knees knife knife knock knots known koala
labor laces laden lager lakes lance lanky lapel larch large laser lasso
later laugh leads leaks leaky leans leapt learn lease least leave ledge
leech leeks leeway lefts legal lemon lemur level lever lifts light liked
likes lilac limbs limes limit liner liner lined lines linen links lions
lists liter lithe liver lives loafs loafy loath lobby local locks locus
lodge lofty logic looks loops loose loots lords loser loses lousy lovely
lowly loyal lucid lucky lumps lunar lunch lungs lying lyric magic magma
maids mails maker maple march marsh masks match mates maths matte mauve
maybe mayor maze meals means meant medal media meets melon melts memos
mercy merge merit merry messy metal meter mews midst might milky miner
minor mints minus mirth missy mists mixed mixer model modem moist molar
molds moles molts money month mood moods moose moral morph moths motif
motto mound mount mourn mouse mouth moved mover moves movie mowed mower
mucky muddy muffs mugs muggy mules munch mural music musky musts muted
nadir naive naked named names nappy nasal nasty natal naval navel needs
needy negro nerve never newer newly nicer niche niece night nimbi nines
ninja ninth nippy noble nodes noise noisy nomad nomic noons noose norms
north notch noted notes notty nouns novel nudge nurse nymph oaken oases
oasis oaths obese occur ocean octet odors offer often olden olive omits
onion onset onto ooze opens opera opted orbit organ other otter ought
ounce ours outdo outer outgo overt owing owned owner oxide pacer paces
packs pagan pages paint pairs palms panda pants paper parks parts party
paste patch paths patio pause peace peach peaks pearl pecan pedal
penal pence perch peril petal phase phone photo piano picks piers piety
piggy piles pills pilot pinch pines pings pinks pious pivot pixel pizza
place plain plait plane plank plans plant plate plays plaza plead pleat
plies plops plots plows pluck plumb plump plums plumy pluto plush poems
poets point poise poker polar poles polka polls polyp ponds pools poppy
popup porch pores porks ports posed poser poses posit posse posts pouch
pound pours powder power prank prawn preen press preys price prick pride
pried prime print prior prism prize probe prods prods prone prongs proof
props prose proud prove proxy prude prune psalm pulps pulse pumas pumps
punch pupae purer purge purrs purse putty pylon quack quail quake quart
queen queer quell query quest queue quick quiet quill quilt quips quirk
quite quota quote rabid races radar radii radio rafts rainy raise rally
ramps ranch range ranks rapid raspy rated rater rates ratio raven razor
reach react reads ready realm reams reaps rebel recap reels refit refit
reign relax remit renal renew repay rerun reset retry reuse rifle right
rigid rinse riots ripen risen rival river rivet roads roams roast robes
robin robot rocks rocky rodeo roger rogue roles rolls roman roofs rooms
roost roots roper ropes roses rouge rough round rouse route rover rowdy
royal rugby ruler rules rural saint salad sales salts salty salvo sandy
sappy satin sauce saucy saved saver saves savor sawed scale scalp scam
scams scans scaly scamp scant scare scarf scary scoff scold scoop scoot
scope score scorn scout scram scrap screw scrub scuba scuff seals sects
sedan seeds seedy seeks seems seize sells semis sends sense septa serfs
serve setup seven sever sewer shack shade shady shaft shake shaky shall
sham shame shape share shark sharp shave shawl shear sheds sheen sheep
sheer sheet shelf shell shied shift shine shins shiny ships shirk shirt
shock shoes shone shoot shops shore short shots shout shove shown shows
shred shrew shrub shrug shyly sibyl sided sides siege sieve sifts sighs
sight sigma silly silos since sings sinks sinus sired siren sissy sites
sixes sixth sixty sized sizes skate skewl skids skies skiff skill skimp
skins skirt skits skull skunk slabs slack slain slang slant slash slate
slave sleds sleek sleep sleet slept slice slick slide slime slimy sling
slink slips slits slits slope slosh sloth slows sluff slump slung slunk
slurp slush small smart smash smear smell smelt smile smirk smite smith
smock smoke smoky smolt snack snail snake snaky snaps snare snarl snath
sneak sneer sneeze snide sniff snipe snips snore snort snout snowy snubs
snugs soaks soaps soapy soars sober socks sodas sofas softs soggy soils
solar soles solid solos solve sonar songs sonic sooth sorry sorts souls
sound soups soupy south sowed sower space spade spank spans spark spasm
spats spawn speak spear specs speed spell spelt spend spent sperm spice
spicy spied spiel spies spike spiky spill spilt spine spins spiny spire
spits splat splay split spoil spoke spoof spook spool spoon spore sport
spots spout spray spree sprig sprit sprue spume spunk spurn spurs spurt
squad squat squib stack staff stage stags stain stair stake stale stalk
stall stamp stand staph stare stark stars start stash state stave stays
stead steak steal steam steed steel steep steer stein stems steno steps
stern stews stick stiff still stilt sting stink stint stirs stoat stock
stoic stoke stole stomp stone stood stool stoop stops store stork storm
story stout stove stows strap straw stray strep strew strip strut stub
stubs stuck studs study stuff stump stuns stung stunk stunt style suave
suede sugar suite sulfa sulky sully sunny sunup super surge swamp swamy
swank swans swarm swath sways swear sweat sweep sweet swell swept swift
swill swims swine swing swirl swish swiss swoon swoop sword swore sworn
swung sylph synch synod syrup table taboo tacit tacks tacky talcs talks
tally talon tamed tames taped taper tapir tarot tarps tarry tasks taste
tasty taunt tawny taxis teach teams tears teary tease teddy teens teeny
teeth telex tells temps tempt tends tenor tense tenth tents term terms
tests texts thank thaws theft their theme there these theta thick thief
thigh thine thing think thins third thong thorn those three threw throb
throw thrum thuds thumb thump thyme tiara tical tides tiers tiger tight
tilde tiles tilts timer times timid tinge tints tipsy tired tires titan
tithe title toads toast today toes toils token tokes tolls tombs tonal
toned tones tongs tonic tooth toots topic topaz torch torsi torso torus
total totem touch tough tours tout towed towel tower towns toxic trace
track trade trail train trait tramp traps trash trawl tread treat trees
trend tress trial tribe trick tried tries trims trios tripe trips trite
trout trove truce truck truer truly trump trunk truss trust truth tubas
tubed tuber tubes tucks tufts tulip tummy tuned tuner tunes turfs turns
tutor tweed tweet twice twigs twins twirl twist tying tyros udder ultra
unbar uncle uncut under undid undue unfit unfix unify union unite units
unity until unwed upend upper upset urban urged urges urine usage usher
using usual utero uteri uvula vague vales valet valid valor value valve
vamps vapid vapor vault vaunt veers veils velar vends venom vents venue
verbs verge verse vests veers vexes vials vibes vicar video views vigil
vigor villa vinyl viola viper viral virus visas visit vista vital vitae
vivid vixen vocal vodka vogue voice voids voile volts vomit voter votes
vouch vowed vowel vowels vying wacky waded wader wades wafer waged wager
wages wagon wails waist waits waive waked waken wales waltz waned wanes
wants wards wares warms warns warps warts wasps waste watch water waved
waver waves waxed waxen waxer ways weary weave webby wedge weeds weeks
weeps weepy weigh weird welds wells welts wench wends wests wetly whale
wharf wheat wheel wheeze whelm whelp where which whiff whigs while whim
whims whine whiny whips whirl whirr whisk whist white whole whoop whose
whoso wicks widen wider widow width wield wifey wight wilds wiles wills
wilts wimps wince winch winds windy wines wings winks winos wiped wiper
wipes wired wires wiser wisps wispy witch withe witty wives woken wolfs
woman women woods woody wooed woods wooed wooly woozy words wordy works
world worms wormy worry worse worst worth would wound woven wrack wraith
wraps wrath wreak wreck wrens wrest wring wrist write writs wrong wrote
wrung wryly yacht yards yarns yawls yawns yeahs yearn years yeast yells
yelps yenta yeses yield yodel yokel yokes yolks young yours youth yowls
yucks yucky yummy zappy zeals zebra zeros zests zesty zilch zincs zines
zings zippy zlote zombi zoned zones
"""


def _build_fallback_words() -> set[str]:
    return {w for w in _FALLBACK_RAW.split() if w}


class DictionaryLoader:
    SYSTEM_PATHS = (
        "/usr/share/dict/words",
        "/usr/dict/words",
        "/usr/share/dict/american-english",
        "/usr/share/dict/british-english",
    )
    # Always-present short words even when a system dictionary lacks them.
    ESSENTIAL_SHORT = frozenset({
        "a", "i", "an", "am", "as", "at", "be", "by", "do", "go", "he",
        "if", "in", "is", "it", "me", "my", "no", "of", "on", "or",
        "so", "to", "up", "us", "we",
    })

    @classmethod
    def load(cls, user_path: str | None, min_len: int,
             max_len: int) -> tuple[set[str], str]:
        sources_tried: list[str] = []
        words: set[str] = set()
        source = "fallback"

        candidate_paths: list[str] = []
        if user_path:
            candidate_paths.append(user_path)
        candidate_paths.extend(cls.SYSTEM_PATHS)

        for path in candidate_paths:
            sources_tried.append(path)
            try:
                p = Path(path)
                if not p.is_file():
                    continue
                with p.open("r", encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        w = line.strip().lower()
                        if not w or not w.isalpha():
                            continue
                        if len(w) < min_len or len(w) > max_len:
                            continue
                        words.add(w)
                if words:
                    source = str(p)
                    break
            except OSError:
                continue

        if not words:
            words = _build_fallback_words()
            words = {w for w in words if min_len <= len(w) <= max_len}
            source = "embedded fallback"

        # Always include essentials so the simulation has a real shot at
        # the sub-3-letter words that random text actually produces.
        words.update(cls.ESSENTIAL_SHORT)
        return words, source
