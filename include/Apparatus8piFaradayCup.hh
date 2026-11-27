
#ifndef APPARATUS8PIFARADAYCUP_HH
#define APPARATUS8PIFARADAYCUP_HH

#include "globals.hh"
#include "G4ThreeVector.hh"
#include "G4Transform3D.hh"

class G4LogicalVolume;
class G4VPhysicalVolume;

///////////////////////////////////////////////////////////////////////
// Apparatus8piFaradayCup
// 
// Cup frame (before placement)
//   origin = center of the holder box
//   axis = z. The FRONT of the cup (open end, looking from -z) is at -z, the bolt end at +z.
//   body = starts 5.5 mm behind the holder front face and is 16.7mm long, so the bolt end
//          sticks out 0.8mm through the rear of the 21.4 mm deep holder.
//
// Build() places the holder and body as siblings in the experimental hall, both with the
// rigid transform 'placement' (cup frame -> world). The holder is a G4SubtractionSolid: the cavity
// removes the holde material where the body (and the cup interior / front bore) is.
///////////////////////////////////////////////////////////////////////
class Apparatus8piFaradayCup
{
public:
    Apparatus8piFaradayCup();
    ~Apparatus8piFaradayCup();

    void Build(G4LogicalVolume* expHallLog, const G4Transform3D& placement = G4Transform3D());

private:
    G4LogicalVolume* fExpHallLog = nullptr;

    // LogicalVolumes used in Apparatus8piFaradayCup()
    G4LogicalVolume* fFaradayCupHolderLog = nullptr;
    G4LogicalVolume* fFaradayCupBodyLog = nullptr;
    G4LogicalVolume* fFaradayCupCollLog = nullptr;
    
    // Physical Volumes used in Apparatus8piFaradayCup()

    G4VPhysicalVolume* fFaradayCupHolderPhys = nullptr;
    G4VPhysicalVolume* fFaradayCupBodyPhys = nullptr;
    G4VPhysicalVolume* fFaradayCupCollPhys = nullptr;

    ///////////////////////////////////////////////////////////////////
    // Apparatus8piFaradayCup Properties
    ///////////////////////////////////////////////////////////////////

    // Materials
    G4String fFaradayCupHolderMat = "Peek";
    G4String fFaradayCupBodyMat = "G4_Ta";
    G4String fFaradayCupCollMat = "G4_Ta";

    // cup frame -> world
    G4Transform3D fPlacement;
    // origin of the body frame (Center of its front face) in the cup frame
    G4ThreeVector fBodyPosInHolder;

    G4ThreeVector fCollPosInHolder;

    // internal methods for ConstructApparatus8piFaradayCup() for Building
    void BuildApparatus8piFaradayCup();

    // internal methods for ConstructApparatus8piFaradayCup() for Placing
    void PlaceApparatus8piFaradayCup();
    
};

#endif
