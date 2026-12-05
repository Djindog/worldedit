"""Compare identical model walks with and without the optional museum bounds guard."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
from src.gallery_sim import GallerySimulator
from src.gallery_bounds import ENTRANCE, player_cell
from src.world_engine import WorldEditEngine


def main():
    out = Path("outputs/gallery_integration")
    out.mkdir(parents=True, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=False)
    engine.reset(seed=42)
    sim = GallerySimulator()  # ground truth for scoring only
    gallery = engine.gallery
    routes = {"display_wall": [1]*38, "west_wall": [1]*10+[3]*100}
    measurements = {}
    for name, actions in routes.items():
        records = []
        for clamp in [False, True]:
            gallery.clamp = clamp
            result = gallery.enter(seed=1000)
            origin = player_cell(gallery.memory)
            state = sim.entrance_state()
            reference = (state.x, state.y)
            errors, targets, stops, offsets, pics = [], [], [], [], []
            for i, action in enumerate(actions):
                state = sim.step(state, action)
                result = engine.step(action)
                assert gallery.inside
                x,y = player_cell(gallery.memory)
                dx,dy = 4*(x-origin[0]),4*(y-origin[1])
                offsets.append([dx,dy])
                errors.append(abs(dx-state.x+reference[0])+abs(dy-state.y+reference[1]))
                stops.append(result.get('gallery_clamped',False))
                targets.append(gallery.looking_at())
                if i in [0, 15, len(actions)-1]:
                    pics.append(Image.fromarray(result['frame']))
            records.append(pics)
            measurements[f'{name}/{clamp}'] = dict(final_offset=offsets[-1], reference_offset=[state.x-reference[0],state.y-reference[1]], final_error=errors[-1],mean_error=float(np.mean(errors)), guard_steps=sum(stops), targets=sorted(set(v for v in targets if v is not None)))
            gallery.exit()
            print(name, clamp, measurements[f'{name}/{clamp}'],flush=True)
        sheet=Image.new('RGB',(384*3,280*2)); draw=ImageDraw.Draw(sheet)
        for row,pics in enumerate(records):
            for col,im in enumerate(pics):
                sheet.paste(im,(384*col,row*280+24))
                draw.text((384*col+5,row*280+4),f'Guard {"on" if row else "off"} | step {([1,16,len(actions)])[col]}',fill='white')
        sheet.save(out/f'{name}.jpg',quality=93)
    (out/'bounds.json').write_text(json.dumps(measurements,indent=2))


if __name__ == '__main__':
    main()
