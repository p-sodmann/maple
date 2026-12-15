//! Person/face-queue queries for the People page and the face-tagging window.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use maple_db::{lock_db, FaceDetection, PersonWithRep};

use crate::transforms::is_real_detection;

/// Publish the grid and its queue count together. Either query can fail,
/// in which case the controller keeps both values from its last refresh.
pub struct PeopleSnapshot {
    pub persons: Vec<PersonWithRep>,
    pub untagged_count: usize,
}

pub fn load_people(db: &Mutex<maple_db::Database>) -> anyhow::Result<PeopleSnapshot> {
    let guard = lock_db(db);
    Ok(PeopleSnapshot {
        persons: guard.all_persons_with_representatives()?,
        untagged_count: guard.untagged_face_count()?,
    })
}

/// One face awaiting review in the face-tagging queue, with the source
/// image path needed to render its crop.
pub struct UntaggedFace {
    pub path: PathBuf,
    pub face: FaceDetection,
}

/// Collect every real untagged non-skipped face across all present images.
pub fn collect_untagged_faces(db: &Arc<Mutex<maple_db::Database>>) -> anyhow::Result<Vec<UntaggedFace>> {
    let guard = lock_db(db);
    let image_ids = guard.images_with_untagged_faces()?;
    let mut out = Vec::new();
    for image_id in image_ids {
        let img = guard.image_by_id(image_id)?
            .ok_or_else(|| anyhow::anyhow!("Missing image {image_id} in face queue"))?;
        for face in guard.faces_for_image(image_id)? {
            if face.person_id.is_none() && !face.skipped && is_real_detection(&face) {
                out.push(UntaggedFace { path: img.path.clone(), face });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn people_snapshot_tracks_the_queue_even_before_the_first_assignment() {
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(Mutex::new(maple_db::Database::open(&dir.path().join("library.db")).unwrap()));
        let empty = load_people(&db).unwrap();
        assert!(empty.persons.is_empty());
        assert_eq!(empty.untagged_count, 0);

        let face = {
            let guard = lock_db(&db);
            let path = dir.path().join("a.jpg");
            guard.insert_image(&path, &[1; 32], 32).unwrap();
            let id = guard.image_id_for_path(&path).unwrap().unwrap();
            guard.insert_face_detection(id, [0.0, 0.0, 1.0, 1.0], &[1.0, 0.0], 0.9).unwrap()
        };
        let queued = load_people(&db).unwrap();
        assert!(queued.persons.is_empty());
        assert_eq!(queued.untagged_count, 1);
        assert_eq!(collect_untagged_faces(&db).unwrap()[0].face.id, face);

        let person = lock_db(&db).upsert_person("Ada").unwrap();
        lock_db(&db).assign_face_to_person(face, Some(person)).unwrap();
        let tagged = load_people(&db).unwrap();
        assert_eq!(tagged.persons[0].name, "Ada");
        assert_eq!(tagged.untagged_count, 0);
        assert!(collect_untagged_faces(&db).unwrap().is_empty());
    }
}
